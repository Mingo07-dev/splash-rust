//! Projections with a bias and what follows them, as a vision tower has them:
//! of bf16 weights, Q8_0 or Q4_1.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/ops/DenseLinear.cpp (Apache-2.0; see NOTICE). Changes: only the
//! Apple7/8 tiles, three epilogues; the grid of the quantized tile as in
//! 1.8.2-m1 (9fbac1ee), whose kernel this is.

use splash_metal::{Buffer, CommandGraph, Device, PipelineKey, Size3};

use super::dispatch;
use crate::planes::Planes;
use crate::vision::weights::{DenseWeights, Matrix};
use crate::{ModelError, Result};

/// What inputs and outputs are a multiple of, for every tile.
const WIDTH_STEP: u32 = 128;
/// Rows that the largest tiles read at once, zeros after the last ones.
const TILE_ROWS: u32 = 64;
/// Inputs from which the wide tile is the faster.
const WIDE_INPUTS: u32 = 4096;
/// Threadgroups a GPU core up to which the smaller tiles are the faster.
const SMALL_GROUPS: u32 = 24;
const MEDIUM_GROUPS: u32 = 128;

/// Of the quantized tile.
const QUANTIZED_ROWS: u32 = 128;
const QUANTIZED_OUTPUTS: u32 = 64;
const QUANTIZED_THREADS: u32 = 128;
/// Rows that each of its SIMD groups stores, whether or not there are as many.
const STORED_ROWS: u32 = 32;

/// `DenseLinearParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct FloatParams {
    rows: u32,
    output_size: u32,
    input_size: u32,
    padding: u32,
}

/// `DenseQuantizedParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct QuantizedParams {
    input_size: u32,
    /// Past the last row.
    end: u32,
    first_row: u32,
    output_size: u32,
}

/// What becomes of a projection's sums, the bias with them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Epilogue {
    /// They are the output, bf16.
    None,
    /// The output is their GELU, the one by the error function; bf16.
    Gelu,
    /// They are added to the output, fp32.
    Residual,
}

impl Epilogue {
    /// What it adds to a kernel's name.
    fn suffix(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Gelu => "_gelu_erf",
            Self::Residual => "_residual",
        }
    }

    /// Of an output value.
    fn bytes(self) -> usize {
        match self {
            Self::None | Self::Gelu => size_of::<u16>(),
            Self::Residual => size_of::<f32>(),
        }
    }
}

/// Rows and columns of the outputs a threadgroup of the bf16 kernels computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tile {
    rows: u32,
    columns: u32,
    threads: u32,
}

const SMALL: Tile = tile(8, 64, 64);
const MEDIUM: Tile = tile(16, 64, 64);
const LARGE: Tile = tile(64, 128, 256);
const WIDE: Tile = tile(32, 256, 256);

const fn tile(rows: u32, columns: u32, threads: u32) -> Tile {
    Tile {
        rows,
        columns,
        threads,
    }
}

impl Tile {
    fn of(rows: u32, outputs: u32, inputs: u32, cores: u32) -> Self {
        let up_to = |tile: Tile, groups: u32| {
            let grid = tile.grid(rows, outputs);
            u64::from(grid.x) * u64::from(grid.y) <= u64::from(groups) * u64::from(cores)
        };
        if up_to(SMALL, SMALL_GROUPS) {
            SMALL
        } else if up_to(MEDIUM, MEDIUM_GROUPS) {
            MEDIUM
        } else if inputs >= WIDE_INPUTS && outputs.is_multiple_of(WIDE.columns) {
            WIDE
        } else {
            LARGE
        }
    }

    fn grid(self, rows: u32, outputs: u32) -> Size3 {
        Size3::new(rows.div_ceil(self.rows), outputs / self.columns, 1)
    }
}

/// Rows that the input of a projection of `rows` rows has room for. Those past
/// the last are read, so they must be finite.
pub fn dense_rows(rows: u32) -> u32 {
    rows.next_multiple_of(TILE_ROWS)
}

/// The projections of a GPU of `cores` cores.
#[derive(Clone, Copy, Debug)]
pub struct DenseOps {
    pub cores: u32,
}

impl DenseOps {
    pub fn new(device: &Device) -> Self {
        let cores = device.capabilities().gpu_cores;
        Self { cores }
    }

    /// Projects `rows` bf16 rows of `input`, a buffer of [`dense_rows`] rows.
    /// The output's rows after them up to a multiple of 32 are written too if
    /// it has them.
    pub fn project(
        self,
        graph: &mut CommandGraph,
        weights: &DenseWeights,
        input: &Buffer,
        output: &Buffer,
        rows: u32,
        epilogue: Epilogue,
    ) -> Result<()> {
        let DenseWeights { bias, .. } = weights;
        let (outputs, inputs) = (weights.rows as usize, weights.columns as usize);
        let fits = [weights.rows, weights.columns]
            .iter()
            .all(|width| width.is_multiple_of(WIDTH_STEP))
            && bias.len() >= outputs * size_of::<u16>()
            && input.len() >= dense_rows(rows) as usize * inputs * size_of::<u16>()
            && output.len() >= rows as usize * outputs * epilogue.bytes();
        if !fits {
            return Err(ModelError::Unsupported(format!(
                "a projection of {rows} rows by {outputs} x {inputs} weights"
            )));
        }
        let call = Call {
            weights,
            input,
            output,
            rows,
            epilogue,
        };
        match &weights.matrix {
            Matrix::Floats(matrix) => call.floats(graph, matrix, self.cores),
            Matrix::Planes(planes) => call.planes(graph, planes),
        }
        Ok(())
    }
}

/// A projection whose buffers are large enough.
struct Call<'a> {
    weights: &'a DenseWeights,
    input: &'a Buffer,
    output: &'a Buffer,
    rows: u32,
    epilogue: Epilogue,
}

impl Call<'_> {
    fn floats(&self, graph: &mut CommandGraph, matrix: &Buffer, cores: u32) {
        let (outputs, inputs) = (self.weights.rows, self.weights.columns);
        let tile = Tile::of(self.rows, outputs, inputs, cores);
        let Tile { rows, columns, .. } = tile;
        let suffix = self.epilogue.suffix();
        graph.push(dispatch(
            PipelineKey::new(format!("dense_linear_mma_m{rows}n{columns}{suffix}")),
            [self.input, matrix, &self.weights.bias, self.output]
                .map(Buffer::clone)
                .to_vec(),
            &FloatParams {
                rows: self.rows,
                output_size: outputs,
                input_size: inputs,
                padding: 0,
            },
            tile.grid(self.rows, outputs),
            tile.threads,
        ));
    }

    fn planes(&self, graph: &mut CommandGraph, planes: &Planes) {
        let row_bytes = self.weights.rows as usize * self.epilogue.bytes();
        let stored = self.rows.next_multiple_of(STORED_ROWS) as usize;
        let whole = if self.output.len() >= stored * row_bytes {
            self.rows
        } else {
            self.rows / STORED_ROWS * STORED_ROWS
        };
        if whole > 0 {
            self.plane_rows(graph, planes, "", [0, whole]);
        }
        if whole < self.rows {
            self.plane_rows(graph, planes, "_bounded", [whole, self.rows]);
        }
    }

    /// The rows from `first` to `end` by an instance of the quantized tile:
    /// the `_bounded` one stores no row past the end.
    fn plane_rows(
        &self,
        graph: &mut CommandGraph,
        planes: &Planes,
        instance: &str,
        [first, end]: [u32; 2],
    ) {
        let name = planes.format.name;
        let suffix = self.epilogue.suffix();
        let bias = &self.weights.bias;
        let buffers = [
            self.input,
            &planes.plane0,
            &planes.plane1_slot(),
            &planes.meta,
            self.output,
            bias,
            // The scale of an epilogue not used here.
            bias,
        ];
        graph.push(dispatch(
            PipelineKey::new(format!("gguf_prefill_{name}_dense{suffix}{instance}")),
            buffers.map(Buffer::clone).to_vec(),
            &QuantizedParams {
                input_size: self.weights.columns,
                end,
                first_row: first,
                output_size: self.weights.rows,
            },
            Size3::new(
                (end - first).div_ceil(QUANTIZED_ROWS),
                self.weights.rows / QUANTIZED_OUTPUTS,
                1,
            ),
            QUANTIZED_THREADS,
        ));
    }
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests {
    use splash_gguf::{TensorType, dequantize_to_vec};

    use super::*;
    use crate::float::{bf16_bits, bf16_round, bf16_to_f32, f16_bits, f16_to_f32};
    use crate::quant::QuantFormat;
    use crate::reference;
    use crate::vision::reference::gelu;

    /// Half a step of eight bits, and the rounding of a long fp32 sum by the
    /// magnitude of its terms.
    const BF16_ERROR: f32 = 1.01 / 256.0;
    const SUM_ERROR: f32 = 1e-4;
    /// Rows after the output's, which stay as they were.
    const GUARD: usize = 32;
    const EPILOGUES: [Epilogue; 3] = [Epilogue::None, Epilogue::Gelu, Epilogue::Residual];

    /// Numbers of no regular pattern.
    fn words(seed: u32) -> impl Iterator<Item = u32> {
        (seed..).map(|at| at.wrapping_mul(2_654_435_761).rotate_left(15) ^ at)
    }

    fn noise(count: usize, seed: u32, scale: f32) -> Vec<f32> {
        let value = |word: u32| ((word >> 8) as f32 / (1 << 23) as f32 - 1.0) * scale;
        let values = words(seed).map(value).map(bf16_round);
        values.take(count).collect()
    }

    fn bits(values: &[f32]) -> Vec<u16> {
        values.iter().copied().map(bf16_bits).collect()
    }

    /// The weights of a projection and what they stand for, row by row.
    struct Sample {
        weights: DenseWeights,
        matrix: Vec<f32>,
        bias: Vec<f32>,
    }

    impl Sample {
        fn floats(device: &Device, rows: u32, columns: u32) -> Self {
            let matrix = noise((rows * columns) as usize, 1, 0.1);
            let buffer = device.buffer_with(&bits(&matrix)).unwrap();
            Self::new(device, rows, columns, Matrix::Floats(buffer), matrix)
        }

        /// Of blocks of 32 random codes with a scale of their own, and the
        /// lowest value where the type has one.
        fn planes(device: &Device, dtype: TensorType, rows: u32, columns: u32) -> Self {
            let halves = if dtype == TensorType::Q4_1 { 2 } else { 1 };
            let codes = dtype.type_size() as usize - 2 * halves;
            let mut words = words(7);
            let mut native = Vec::new();
            for _ in 0..rows * columns / 32 {
                for half in 0..halves {
                    let scale = f64::from(words.next().unwrap() >> 16) / 65536.0 * 0.01;
                    let value = if half == 0 { scale } else { -8.0 * scale };
                    native.extend(f16_bits(value).to_le_bytes());
                }
                native.extend(words.by_ref().take(codes).map(|word| (word >> 24) as u8));
            }
            let format = QuantFormat::of(dtype).unwrap();
            let planes = Planes::empty(device, format, rows, columns).unwrap();
            planes.fill(device, &native).unwrap();
            // The kernels multiply weights rounded to half.
            let matrix = dequantize_to_vec(dtype, &native).unwrap();
            let matrix = matrix.into_iter().map(f64::from).map(f16_bits);
            let matrix = matrix.map(f16_to_f32).collect();
            Self::new(device, rows, columns, Matrix::Planes(planes), matrix)
        }

        fn new(device: &Device, rows: u32, columns: u32, matrix: Matrix, values: Vec<f32>) -> Self {
            let bias = noise(rows as usize, 3, 0.5);
            Self {
                weights: DenseWeights {
                    rows,
                    columns,
                    matrix,
                    bias: device.buffer_with(&bits(&bias)).unwrap(),
                },
                matrix: values,
                bias,
            }
        }

        /// Projects `rows` rows and checks some of them, with room after the
        /// output's for those of a whole tile or without.
        fn check(&self, device: &Device, cores: u32, rows: usize, epilogue: Epilogue, room: bool) {
            let (outputs, columns) = (self.weights.rows as usize, self.weights.columns as usize);
            let label = format!("{outputs} x {columns}, {rows} rows, {epilogue:?}, {room}");
            let mut input = noise(rows * columns, 11, 1.0);
            let checked: Vec<usize> = [0, 7, 8, 31, 32, 63, 64, rows - 1].into();
            let checked = checked.into_iter().filter(|&row| row < rows);
            let taken: Vec<usize> = checked.collect();
            let of_taken: Vec<f32> = taken
                .iter()
                .flat_map(|row| &input[row * columns..][..columns])
                .copied()
                .collect();
            let sums = reference::project(&of_taken, &self.matrix, columns);

            input.resize(dense_rows(rows as u32) as usize * columns, 0.0);
            let input = device.buffer_with(&bits(&input)).unwrap();
            let before = noise((rows + GUARD) * outputs, 13, 1.0);
            let whole = if epilogue == Epilogue::Residual {
                device.buffer_with(&before).unwrap()
            } else {
                device.buffer_with(&bits(&before)).unwrap()
            };
            let given = if room { rows + GUARD } else { rows };
            let output = whole.view(0, given * outputs * epilogue.bytes()).unwrap();
            let mut graph = CommandGraph::new();
            DenseOps { cores }
                .project(
                    &mut graph,
                    &self.weights,
                    &input,
                    &output,
                    rows as u32,
                    epilogue,
                )
                .unwrap();
            device.run(&graph).unwrap();

            let after: Vec<f32> = if epilogue == Epilogue::Residual {
                whole.read().unwrap()
            } else {
                let stored = whole.read::<u16>().unwrap();
                stored.into_iter().map(bf16_to_f32).collect()
            };
            if !room {
                let end = rows * outputs;
                assert!(after[end..] == before[end..], "{label}: past the end");
            }
            for (at, &(sum, magnitude)) in sums.iter().enumerate() {
                let (row, column) = (taken[at / outputs], at % outputs);
                let value = sum + self.bias[column];
                let place = row * outputs + column;
                let (value, rounding) = match epilogue {
                    Epilogue::None => (value, BF16_ERROR),
                    Epilogue::Gelu => (gelu(value), BF16_ERROR),
                    Epilogue::Residual => (value + before[place], 0.0),
                };
                let allowed = value.abs() * rounding + (magnitude + 1.0) * SUM_ERROR;
                let got = after[place];
                assert!(
                    (got - value).abs() <= allowed,
                    "{label}: row {row}, output {column} is {got}, wanted {value} ± {allowed}"
                );
            }
        }
    }

    #[test]
    fn the_tile_grows_with_the_rows() {
        let of = |rows, inputs| Tile::of(rows, 1536, inputs, 32);
        assert_eq!(of(256, 1280), SMALL);
        assert_eq!(of(257, 1280), MEDIUM);
        assert_eq!(of(2736, 1280), LARGE);
        assert_eq!(of(2736, 4096), WIDE);
    }

    #[test]
    fn bf16_weights_project_rows_on_every_tile() {
        let device = Device::new().unwrap();
        let narrow = Sample::floats(&device, 256, 256);
        for (rows, tile) in [(1, SMALL), (31, SMALL), (100, MEDIUM), (520, LARGE)] {
            assert_eq!(Tile::of(rows as u32, 256, 256, 1), tile);
            for epilogue in EPILOGUES {
                narrow.check(&device, 1, rows, epilogue, false);
            }
        }
        let wide = Sample::floats(&device, 256, WIDE_INPUTS);
        assert_eq!(Tile::of(520, 256, WIDE_INPUTS, 1), WIDE);
        wide.check(&device, 1, 520, Epilogue::Gelu, false);
    }

    #[test]
    fn quantized_weights_project_rows_and_write_none_past_the_end() {
        let device = Device::new().unwrap();
        for dtype in [TensorType::Q8_0, TensorType::Q4_1] {
            let sample = Sample::planes(&device, dtype, 256, 1024);
            for rows in [1, 32, 100, 257] {
                for epilogue in EPILOGUES {
                    sample.check(&device, 32, rows, epilogue, false);
                }
            }
            sample.check(&device, 32, 100, Epilogue::Residual, true);
        }
    }

    #[test]
    fn a_projection_without_room_is_refused() {
        let device = Device::new().unwrap();
        let sample = Sample::floats(&device, 256, 256);
        let buffer = |rows: usize| device.buffer_with(&vec![0u16; rows * 256]).unwrap();
        let project = |input: &Buffer, output: &Buffer, epilogue| {
            let mut graph = CommandGraph::new();
            DenseOps::new(&device).project(&mut graph, &sample.weights, input, output, 65, epilogue)
        };
        let (input, output) = (buffer(128), buffer(65));
        assert!(project(&input, &output, Epilogue::None).is_ok());
        assert!(project(&buffer(127), &output, Epilogue::None).is_err());
        assert!(project(&input, &buffer(64), Epilogue::None).is_err());
        assert!(project(&input, &output, Epilogue::Residual).is_err());
    }
}
