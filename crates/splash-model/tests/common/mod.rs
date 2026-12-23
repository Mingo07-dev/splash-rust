//! What the tests on M6's weights share.

// Each test binary uses a part.
#![allow(dead_code)]

use splash_gguf::{GgufFile, TensorType, dequantize_to_vec};
use splash_metal::{Buffer, CommandGraph, Device};
use splash_model::float::{bf16_bits, bf16_round, bf16_to_f32};
use splash_model::ops::{Input, LinearOps, LinearScratch, Target};
use splash_model::qwen4::dimensions::QWEN4_35B;
use splash_model::qwen4::weights::{Planes, WeightLoader};
use splash_model::reference;

pub const HIDDEN: usize = 2048;
/// Rounding of a long fp32 sum, relative to the magnitude of its terms.
pub const SUM_ERROR: f32 = 1e-4;
/// Rounding to bf16, relative to the value: half a step of eight bits.
pub const BF16_ERROR: f32 = 1.01 / 256.0;

pub struct M6 {
    pub device: Device,
    pub file: GgufFile,
}

impl M6 {
    pub fn open() -> Self {
        let path = std::env::var("SPLASH_RUST_M6_GGUF").expect("set SPLASH_RUST_M6_GGUF");
        Self {
            device: Device::new().unwrap(),
            file: GgufFile::open(&path).expect("the M6 GGUF opens"),
        }
    }

    pub fn loader(&self) -> WeightLoader<'_> {
        WeightLoader::new(&self.device, &self.file, &QWEN4_35B)
    }

    /// The stored rows of a tensor `columns` wide.
    pub fn stored(
        &self,
        name: &str,
        columns: usize,
        rows: impl Iterator<Item = usize>,
    ) -> Vec<f32> {
        let tensor = self.file.tensor(name).expect(name);
        let elements: u64 = tensor.dims.iter().product();
        let row_bytes = tensor.bytes.len() / (elements as usize / columns);
        let native: Vec<u8> = rows
            .flat_map(|r| &tensor.bytes[r * row_bytes..][..row_bytes])
            .copied()
            .collect();
        dequantize_to_vec(tensor.dtype, &native).unwrap()
    }

    pub fn run(&self, build: impl FnOnce(&mut CommandGraph)) {
        let mut graph = CommandGraph::new();
        build(&mut graph);
        self.device.run(&graph).unwrap();
    }

    pub fn floats(&self, count: usize) -> Buffer {
        self.device.buffer_with(&vec![f32::NAN; count]).unwrap()
    }

    pub fn bf16(&self, count: usize) -> Buffer {
        self.device.buffer_with(&vec![0x7FC0u16; count]).unwrap()
    }

    /// `rows` rows through `segments`, in a buffer of whole lanes.
    pub fn project(
        &self,
        segments: &[&Planes],
        input: &[f32],
        rows: u32,
        dtype: TensorType,
    ) -> Vec<f32> {
        let outputs = segments.iter().map(|s| s.rows).sum();
        self.project_apart(segments, input, rows, dtype, outputs)
    }

    /// [`Self::project`] to rows `stride` columns apart, returned without what
    /// lies between them.
    pub fn project_apart(
        &self,
        segments: &[&Planes],
        input: &[f32],
        rows: u32,
        dtype: TensorType,
        stride: u32,
    ) -> Vec<f32> {
        let ops = LinearOps {
            cores: self.device.capabilities().gpu_cores,
        };
        let outputs: usize = segments.iter().map(|s| s.rows as usize).sum();
        let lanes = rows.next_multiple_of(8) as usize;
        let mut padded = input.to_vec();
        padded.resize(lanes * segments[0].columns as usize, 0.0);
        let count = lanes * stride as usize;
        let output = if dtype == TensorType::F32 {
            self.floats(count)
        } else {
            self.bf16(count)
        };
        let size = ops.scratch_size(segments, stride, rows).unwrap();
        let scratch = LinearScratch::new(&self.device, size).unwrap();
        let input = self.device.buffer_with(&to_bf16(&padded)).unwrap();
        let target = Target {
            buffer: &output,
            dtype,
            columns: stride,
        };
        // Twice: the second run needs the counters the first one left.
        for _ in 0..2 {
            self.run(|g| {
                ops.project(g, segments, Input::Rows(&input), target, rows, &scratch)
                    .unwrap()
            });
        }
        let values = if dtype == TensorType::F32 {
            output.read().unwrap()
        } else {
            read_bf16(&output)
        };
        values
            .chunks_exact(stride as usize)
            .take(rows as usize)
            .flat_map(|row| &row[..outputs])
            .copied()
            .collect()
    }
}

/// `rows` deterministic rows of bf16 values in about [-scale, scale].
pub fn sample(rows: usize, columns: usize, scale: f32) -> Vec<f32> {
    (0..rows * columns)
        .map(|i| {
            let step = (i as u64 + 1) * 2_654_435_761 % 2001;
            bf16_round((step as f32 / 1000.0 - 1.0) * scale)
        })
        .collect()
}

pub fn to_bf16(values: &[f32]) -> Vec<u16> {
    values.iter().map(|&v| bf16_bits(v)).collect()
}

pub fn read_bf16(buffer: &Buffer) -> Vec<f32> {
    buffer
        .read::<u16>()
        .unwrap()
        .into_iter()
        .map(bf16_to_f32)
        .collect()
}

/// Every value within `relative` of the wanted one, plus `absolute`.
pub fn assert_close(label: &str, got: &[f32], want: &[f32], relative: f32, absolute: f32) {
    assert_eq!(got.len(), want.len(), "{label}: lengths");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let allowed = w.abs() * relative + absolute;
        assert!(
            (g - w).abs() <= allowed,
            "{label}: value {i} is {g}, wanted {w} ± {allowed}"
        );
    }
}

/// The largest error of a chunk of `width` values, relative to its norm.
pub fn relative_error(got: &[f32], want: &[f32], width: usize) -> f32 {
    assert_eq!(got.len(), want.len());
    let norm = |values: &mut dyn Iterator<Item = f32>| values.map(|x| x * x).sum::<f32>().sqrt();
    let chunks = got.chunks_exact(width).zip(want.chunks_exact(width));
    let errors = chunks.map(|(g, w)| {
        let error = norm(&mut g.iter().zip(w).map(|(g, w)| g - w));
        error / norm(&mut w.iter().copied()).max(f32::MIN_POSITIVE)
    });
    errors.fold(0.0, |most, e| if e > most || e.is_nan() { e } else { most })
}

/// `got`, a projection of `input` to `outputs` values a row, at the outputs
/// `checked`, whose weights are `dense`.
pub fn assert_projects(
    label: &str,
    got: &[f32],
    input: &[f32],
    dense: &[f32],
    outputs: usize,
    checked: &[usize],
    rounding: f32,
) {
    let columns = dense.len() / checked.len();
    let want = reference::project(input, dense, columns);
    assert_eq!(got.len() / outputs, input.len() / columns, "{label}: rows");
    for (row, want) in want.chunks_exact(checked.len()).enumerate() {
        for (&output, &(value, magnitude)) in checked.iter().zip(want) {
            let g = got[row * outputs + output];
            let allowed = value.abs() * rounding + magnitude * SUM_ERROR;
            assert!(
                (g - value).abs() <= allowed,
                "{label}: row {row}, output {output} is {g}, wanted {value} ± {allowed}"
            );
        }
    }
}

/// The stored row the kernels read as row `row`, where value heads of
/// `head_rows` rows start at `from`: 32 heads, two to a key head.
pub fn regrouped(row: usize, from: usize, head_rows: usize) -> usize {
    if row < from {
        return row;
    }
    let (head, within) = ((row - from) / head_rows, (row - from) % head_rows);
    from + (head % 2 * 16 + head / 2) * head_rows + within
}
