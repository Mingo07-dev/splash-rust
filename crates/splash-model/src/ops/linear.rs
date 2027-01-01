//! Projections: quantized weights on the decode and prefill tiles, float
//! weights as they are.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/Linear.cpp and LinearGguf.cpp (Apache-2.0; see NOTICE).
//! Changes: only the Apple7/8 tiles, one tensor a dispatch.
//! Tensors that share an input take the tile and K splits of their joint width,
//! as upstream's fused dispatch does, so that they sum in the same order.

use splash_gguf::TensorType;
use splash_metal::{Buffer, CommandGraph, Device, Dispatch, PipelineKey, Size3, Storage};

use super::{GROUP_THREADS, dispatch};
use crate::planes::{Floats, Planes};
use crate::quant::TILE_ROWS;
use crate::selection::{
    LANE_ROWS, LinearTile, PREFILL_ROWS, RowMode, is_narrow_segment, linear_tile,
};
use crate::{ModelError, Result};

/// Outputs a column tile's threadgroup computes.
const COLUMN_OUTPUTS: u32 = 32;
/// Inputs a prepare threadgroup tabulates.
const PREPARE_INPUTS: u32 = 32;
const REGISTER_THREADS: u32 = 128;
const MMA_THREADS: u32 = 64;
const WIDE_THREADS: u32 = 64;
const PREFILL_THREADS: u32 = 128;
/// Outputs and rows a float projection's threadgroup computes.
const FLOAT_OUTPUTS: u32 = 8;
const FLOAT_ROWS: u32 = 32;

/// `GgufColumnParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ColumnParams {
    rows: u32,
    input_size: u32,
    out_stride: u32,
    out_offset: u32,
    format: u32,
    splits: u32,
}

/// `GgufDecodeParams`, of the register, MMA and wide tiles.
#[repr(C)]
#[derive(Clone, Copy)]
struct DecodeParams {
    input_size: u32,
    splits: u32,
    out_stride: u32,
    out_offset: u32,
    spread: u32,
}

/// `GgufPrefillParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct PrefillParams {
    input_size: u32,
    rows: u32,
    out_stride: u32,
    out_offset: u32,
}

/// `GgufPrefillSplitParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct PrefillSplitParams {
    prefill: PrefillParams,
    splits: u32,
}

/// `GgufFloatParams`: up to two projections of the same input.
#[repr(C)]
#[derive(Clone, Copy)]
struct FloatParams {
    rows: u32,
    input_size: u32,
    output_size: [u32; 2],
    out_stride: [u32; 2],
    out_offset: [u32; 2],
}

/// The bf16 rows a projection reads.
#[derive(Clone, Copy)]
pub enum Input<'a> {
    Rows(&'a Buffer),
    /// The scratch's table, which an earlier kernel filled from the rows; only
    /// where [`LinearOps::takes_table`].
    Table,
}

impl<'a> Input<'a> {
    /// The scratch's table if it is `tabulated`, else `rows`.
    pub fn tabulated_or(tabulated: bool, rows: &'a Buffer) -> Self {
        if tabulated {
            Self::Table
        } else {
            Self::Rows(rows)
        }
    }
}

/// Where a projection writes its rows: F32 or BF16, `columns` apart. What a
/// row has past the projection's outputs is not written.
#[derive(Clone, Copy)]
pub struct Target<'a> {
    pub buffer: &'a Buffer,
    pub dtype: TensorType,
    pub columns: u32,
}

impl Target<'_> {
    fn is_f32(&self) -> Result<bool> {
        match self.dtype {
            TensorType::F32 => Ok(true),
            TensorType::BF16 => Ok(false),
            other => Err(ModelError::Unsupported(format!("{} outputs", other.name()))),
        }
    }
}

impl<'a> Target<'a> {
    pub fn bf16(buffer: &'a Buffer, columns: u32) -> Self {
        Self {
            buffer,
            dtype: TensorType::BF16,
            columns,
        }
    }

    pub fn f32(buffer: &'a Buffer, columns: u32) -> Self {
        Self {
            buffer,
            dtype: TensorType::F32,
            columns,
        }
    }
}

/// Bytes of scratch a projection needs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScratchSize {
    table: usize,
    sums: usize,
    partials: usize,
    counters: usize,
}

impl ScratchSize {
    /// What serves both projections, one after the other.
    pub fn max(self, other: Self) -> Self {
        Self {
            table: self.table.max(other.table),
            sums: self.sums.max(other.sums),
            partials: self.partials.max(other.partials),
            counters: self.counters.max(other.counters),
        }
    }
}

/// Scratch the projections of one command graph share.
#[derive(Clone, Debug)]
pub struct LinearScratch {
    size: ScratchSize,
    table: Buffer,
    sums: Buffer,
    partials: Buffer,
    /// Zero between dispatches: the kernels count up and reset.
    counters: Buffer,
}

impl LinearScratch {
    pub fn new(device: &Device, size: ScratchSize) -> Result<Self> {
        let private = |bytes: usize| device.buffer(bytes.max(16), Storage::Private);
        Ok(Self {
            size,
            table: private(size.table)?,
            sums: private(size.sums)?,
            partials: private(size.partials)?,
            counters: device.buffer(size.counters.max(16), Storage::Shared)?,
        })
    }

    /// The register tile's input table and its sums, for a kernel that fills
    /// them in place of the projection's own prepare.
    pub(crate) fn table(&self) -> [&Buffer; 2] {
        [&self.table, &self.sums]
    }
}

/// The table a projection reads in place of its input's rows, for the kernel
/// before it to fill.
#[derive(Clone, Copy, Debug)]
pub struct InputTable<'a> {
    scratch: &'a LinearScratch,
    /// Whether the projection reads the table's sums too.
    sums: bool,
}

impl<'a> InputTable<'a> {
    pub fn scratch(&self) -> &'a LinearScratch {
        self.scratch
    }

    /// The table's values, where nothing reads its sums.
    pub(super) fn values(&self) -> Option<&Buffer> {
        (!self.sums).then_some(&self.scratch.table)
    }

    /// Fills the table from `rows` bf16 rows of `columns` values.
    pub fn fill(&self, graph: &mut CommandGraph, input: &Buffer, columns: u32, rows: u32) {
        let lanes = rows.div_ceil(LANE_ROWS);
        graph.push(prepare(input, columns, lanes, self.scratch));
    }
}

/// Dispatches quantized projections on the tile their shape selects.
#[derive(Clone, Copy, Debug)]
pub struct LinearOps {
    /// GPU cores.
    pub cores: u32,
    pub mode: RowMode,
}

impl LinearOps {
    /// The scratch `rows` rows of [`Self::project`] need for a target whose
    /// rows are `columns` apart: the partials lie as far apart as they do.
    pub fn scratch_size(
        &self,
        segments: &[&Planes],
        columns: u32,
        rows: u32,
    ) -> Result<ScratchSize> {
        let shape = Shape::of(segments)?;
        let floats = |count: u32| count as usize * size_of::<f32>();
        let split = |lanes: u32, splits: u32| {
            let (partials, counters) = if splits > 1 {
                (
                    splits * lanes * LANE_ROWS * columns,
                    shape.outputs / TILE_ROWS,
                )
            } else {
                (0, 0)
            };
            ScratchSize {
                partials: floats(partials),
                counters: floats(counters),
                ..ScratchSize::default()
            }
        };
        Ok(match self.tile(segments, shape, rows)? {
            LinearTile::Column => ScratchSize::default(),
            LinearTile::Register { lanes, splits } => ScratchSize {
                table: floats(lanes * LANE_ROWS * shape.inputs),
                sums: floats(lanes * LANE_ROWS * (shape.inputs / 16 + shape.inputs / 32)),
                ..split(lanes, splits)
            },
            LinearTile::Mma { lanes, splits } => split(lanes, splits),
            LinearTile::Wide { lanes, splits } => {
                let split = split(lanes, splits);
                ScratchSize {
                    table: floats(lanes * LANE_ROWS * shape.inputs),
                    // The table's kernel leaves them.
                    sums: floats(lanes * LANE_ROWS * (shape.inputs / 16 + shape.inputs / 32)),
                    // Each lane reduces its own splits.
                    counters: floats(if splits > 1 {
                        lanes * columns / TILE_ROWS
                    } else {
                        0
                    }),
                    ..split
                }
            }
            LinearTile::Prefill { splits: 1, .. } => ScratchSize::default(),
            LinearTile::Prefill { tiles, splits } => ScratchSize {
                partials: floats(splits * tiles * PREFILL_ROWS * columns),
                counters: floats(tiles * columns / TILE_ROWS),
                ..ScratchSize::default()
            },
        })
    }

    /// Whether `rows` rows of the projection read the scratch's table.
    pub fn takes_table(&self, segments: &[&Planes], rows: u32) -> Result<bool> {
        let tile = self.tile(segments, Shape::of(segments)?, rows)?;
        Ok(tile.reads_table())
    }

    /// The table `rows` rows of the projection read from `scratch`, if they do.
    pub fn input_table<'a>(
        &self,
        segments: &[&Planes],
        rows: u32,
        scratch: &'a LinearScratch,
    ) -> Result<Option<InputTable<'a>>> {
        let sums = segments.iter().any(|s| s.format.sums);
        let tabulated = self.takes_table(segments, rows)?;
        Ok(tabulated.then_some(InputTable { scratch, sums }))
    }

    /// `target = input * weights` for `rows` rows, where each target row holds
    /// the outputs of every segment in turn. On the register and MMA tiles
    /// the input and target must hold whole lanes of [`LANE_ROWS`] rows; what the rows past `rows` hold is computed and left
    /// there.
    pub fn project(
        &self,
        graph: &mut CommandGraph,
        segments: &[&Planes],
        input: Input<'_>,
        target: Target<'_>,
        rows: u32,
        scratch: &LinearScratch,
    ) -> Result<()> {
        self.project_gated(graph, segments, input, None, target, rows, scratch)
    }

    /// `target = silu(gates) * (input * weights)`: [`Self::project`] whose
    /// bf16 outputs go by the activated rows of `gates`, laid out as the
    /// target. Only on the register and prefill tiles, and on the wide one of
    /// uniform blocks, where there are gates.
    #[allow(clippy::too_many_arguments)]
    pub fn project_gated(
        &self,
        graph: &mut CommandGraph,
        segments: &[&Planes],
        input: Input<'_>,
        gates: Option<&Buffer>,
        target: Target<'_>,
        rows: u32,
        scratch: &LinearScratch,
    ) -> Result<()> {
        let needed = self.scratch_size(segments, target.columns, rows)?;
        if needed.max(scratch.size) != scratch.size {
            return Err(ModelError::Unsupported(
                "a projection over its scratch".into(),
            ));
        }
        let shape = Shape::of(segments)?;
        let tile = self.tile(segments, shape, rows)?;
        let held_rows = match tile {
            LinearTile::Column | LinearTile::Prefill { .. } => rows,
            LinearTile::Register { lanes, .. }
            | LinearTile::Mma { lanes, .. }
            | LinearTile::Wide { lanes, .. } => lanes * LANE_ROWS,
        };
        let ending = match (gates, target.is_f32()?) {
            (None, false) => "a",
            (None, true) => "a_f32",
            (Some(gates), false)
                if takes_gates(tile, segments) && gates.len() >= target.buffer.len() =>
            {
                "g"
            }
            (Some(_), _) => {
                return Err(ModelError::Unsupported("gates for this projection".into()));
            }
        };
        let value = if target.is_f32()? { 4 } else { 2 };
        let holds = |buffer: &Buffer, columns: u32, value: usize| {
            buffer.len() >= held_rows as usize * columns as usize * value
        };
        if target.columns < shape.outputs || !holds(target.buffer, target.columns, value) {
            return Err(ModelError::Unsupported(
                "a target of partial rows or lanes".into(),
            ));
        }
        let input = match input {
            Input::Rows(buffer) if !holds(buffer, shape.inputs, 2) => {
                return Err(ModelError::Unsupported("an input of partial lanes".into()));
            }
            Input::Rows(buffer) => Some(buffer),
            Input::Table if !tile.reads_table() => {
                return Err(ModelError::Unsupported("a table without its tile".into()));
            }
            Input::Table => None,
        };
        if let Some(input) = input.filter(|_| tile.reads_table()) {
            let lanes = rows.div_ceil(LANE_ROWS);
            graph.push(prepare(input, shape.inputs, lanes, scratch));
        }
        let mut out_offset = 0;
        for weights in segments {
            let segment = Segment {
                weights,
                out_stride: target.columns,
                out_offset,
                target: target.buffer,
                // A plain epilogue has no operand: the binding must hold one.
                operand: gates.unwrap_or(target.buffer),
                ending,
                scratch,
            };
            graph.push(match (tile, input) {
                (LinearTile::Column, Some(input)) => segment.column(input, rows),
                (LinearTile::Mma { lanes, splits }, Some(input)) => {
                    segment.mma(input, lanes, splits)
                }
                (LinearTile::Prefill { tiles, splits }, Some(input)) => {
                    segment.prefill(input, rows, tiles, splits)
                }
                (LinearTile::Register { lanes, splits }, _) => segment.register(lanes, splits),
                // The two tiles lay out their partials alike.
                (LinearTile::Wide { lanes, splits }, _)
                    if is_narrow_segment(weights.format, weights.rows) =>
                {
                    segment.register(lanes, splits)
                }
                (LinearTile::Wide { lanes, splits }, _) => segment.wide(lanes, splits),
                (_, None) => unreachable!("only these tiles read the table"),
            });
            out_offset += weights.rows;
        }
        Ok(())
    }

    fn tile(&self, segments: &[&Planes], shape: Shape, rows: u32) -> Result<LinearTile> {
        let formats: Vec<_> = segments.iter().map(|s| s.format).collect();
        let Shape { outputs, inputs } = shape;
        linear_tile(self.mode, &formats, rows, outputs, inputs, self.cores).ok_or_else(|| {
            let names: Vec<_> = formats.iter().map(|f| f.name).collect();
            ModelError::Unsupported(format!(
                "{rows} rows by {} {} x {} weights",
                names.join("+"),
                shape.outputs,
                shape.inputs
            ))
        })
    }
}

fn takes_gates(tile: LinearTile, segments: &[&Planes]) -> bool {
    match tile {
        LinearTile::Register { .. } | LinearTile::Prefill { .. } => true,
        LinearTile::Wide { .. } => segments.iter().all(|s| s.format.is_wide_by_blocks()),
        LinearTile::Column | LinearTile::Mma { .. } => false,
    }
}

/// The joint size of a projection's segments.
#[derive(Clone, Copy)]
struct Shape {
    outputs: u32,
    inputs: u32,
}

impl Shape {
    fn of(segments: &[&Planes]) -> Result<Self> {
        let inputs = segments.first().map_or(0, |s| s.columns);
        if inputs == 0 || segments.iter().any(|s| s.columns != inputs) {
            return Err(ModelError::Unsupported(
                "segments of different inputs".into(),
            ));
        }
        Ok(Self {
            outputs: segments.iter().map(|s| s.rows).sum(),
            inputs,
        })
    }
}

/// Fills the scratch's table from `lanes` lanes of input rows.
fn prepare(input: &Buffer, columns: u32, lanes: u32, scratch: &LinearScratch) -> Dispatch {
    dispatch(
        PipelineKey::new("decode_linear_gguf_prepare_f"),
        vec![input.clone(), scratch.table.clone(), scratch.sums.clone()],
        &columns,
        Size3::new(columns / PREPARE_INPUTS, lanes, 1),
        REGISTER_THREADS,
    )
}

/// One tensor of a projection and where its outputs go.
struct Segment<'a> {
    weights: &'a Planes,
    out_stride: u32,
    out_offset: u32,
    target: &'a Buffer,
    /// What the epilogue reads beside the sums.
    operand: &'a Buffer,
    /// Of the kernel's name: its epilogue and the target's type.
    ending: &'static str,
    scratch: &'a LinearScratch,
}

impl Segment<'_> {
    fn column(&self, input: &Buffer, rows: u32) -> Dispatch {
        let format = self.weights.format.id;
        let mut buffers = vec![input.clone()];
        buffers.extend(self.weights_to_counters());
        dispatch(
            PipelineKey::with_constants(format!("gguf_column_{}", self.ending), vec![format; 3]),
            buffers,
            &ColumnParams {
                rows,
                input_size: self.weights.columns,
                out_stride: self.out_stride,
                out_offset: self.out_offset,
                format,
                splits: 1,
            },
            Size3::linear(self.weights.rows / COLUMN_OUTPUTS),
            GROUP_THREADS,
        )
    }

    fn register(&self, lanes: u32, splits: u32) -> Dispatch {
        let kernel = format!("sgf_{}_l{lanes}", self.weights.format.name);
        self.decode(
            &kernel,
            &self.scratch.table(),
            [splits, 1],
            REGISTER_THREADS,
        )
    }

    fn wide(&self, lanes: u32, splits: u32) -> Dispatch {
        let format = self.weights.format.name;
        if self.weights.format.is_wide_by_blocks() {
            let kernel = format!("wide_{format}");
            let table = self.scratch.table();
            return self.decode(&kernel, &table, [splits, lanes], WIDE_THREADS);
        }
        dispatch(
            PipelineKey::new(format!("gguf_decode_wide_{format}_{}", self.ending)),
            [
                &self.scratch.table,
                &self.weights.plane0,
                &self.weights.meta,
                self.target,
                &self.scratch.partials,
                &self.scratch.counters,
            ]
            .map(Buffer::clone)
            .to_vec(),
            &self.decode_params(splits),
            Size3::new(self.weights.rows / TILE_ROWS, splits, lanes),
            WIDE_THREADS,
        )
    }

    fn mma(&self, input: &Buffer, lanes: u32, splits: u32) -> Dispatch {
        let kernel = format!("mma_{}_m{}", self.weights.format.name, lanes * LANE_ROWS);
        self.decode(&kernel, &[input], [splits, 1], MMA_THREADS)
    }

    fn prefill(&self, input: &Buffer, rows: u32, tiles: u32, splits: u32) -> Dispatch {
        let format = self.weights.format.name;
        let mut buffers = vec![input.clone()];
        buffers.extend(self.weights_to_counters());
        let params = PrefillParams {
            input_size: self.weights.columns,
            rows,
            out_stride: self.out_stride,
            out_offset: self.out_offset,
        };
        let groups = Size3::new(tiles, self.weights.rows / TILE_ROWS, splits);
        let kernel = |split: &str| {
            PipelineKey::new(format!("gguf_prefill_mma_{split}{format}_{}", self.ending))
        };
        if splits == 1 {
            // Without splits there are no partials and counters, and an operand
            // only for the epilogue that reads one.
            buffers.truncate(5);
            if self.ending == "g" {
                buffers.push(self.operand.clone());
            }
            return dispatch(kernel(""), buffers, &params, groups, PREFILL_THREADS);
        }
        buffers.push(self.operand.clone());
        let prefill = params;
        let params = PrefillSplitParams { prefill, splits };
        dispatch(kernel("split_"), buffers, &params, groups, PREFILL_THREADS)
    }

    /// In threadgroups of a tile of columns by `splits` by `lanes`, 1 where each
    /// computes every lane.
    fn decode(
        &self,
        kernel: &str,
        inputs: &[&Buffer],
        [splits, lanes]: [u32; 2],
        threads: u32,
    ) -> Dispatch {
        let mut buffers: Vec<Buffer> = inputs.iter().map(|&b| b.clone()).collect();
        buffers.extend(self.weights_to_counters());
        buffers.push(self.operand.clone());
        dispatch(
            PipelineKey::new(format!("gguf_decode_{kernel}_{}", self.ending)),
            buffers,
            &self.decode_params(splits),
            Size3::new(self.weights.rows / TILE_ROWS, splits, lanes),
            threads,
        )
    }

    fn decode_params(&self, splits: u32) -> DecodeParams {
        DecodeParams {
            input_size: self.weights.columns,
            splits,
            out_stride: self.out_stride,
            out_offset: self.out_offset,
            spread: 0,
        }
    }

    /// The bindings every other tile has after its input.
    fn weights_to_counters(&self) -> [Buffer; 6] {
        [
            self.weights.plane0.clone(),
            self.weights.plane1_slot(),
            self.weights.meta.clone(),
            self.target.clone(),
            self.scratch.partials.clone(),
            self.scratch.counters.clone(),
        ]
    }
}

/// `target = input * weights` for `rows` bf16 rows and float weights of a
/// multiple of eight rows.
pub fn float_projection(
    graph: &mut CommandGraph,
    weights: &Floats,
    input: &Buffer,
    target: Target<'_>,
    rows: u32,
) -> Result<()> {
    if !weights.rows.is_multiple_of(FLOAT_OUTPUTS) {
        return Err(ModelError::Unsupported(format!(
            "{} float outputs",
            weights.rows
        )));
    }
    let name = |f32: bool| if f32 { "f32" } else { "bf16" };
    let from = name(weights.dtype == TensorType::F32);
    let to = name(target.is_f32()?);
    graph.push(dispatch(
        PipelineKey::new(format!("gguf_float_{from}_{to}")),
        // The second projection's arguments repeat the first's.
        vec![
            input.clone(),
            weights.buffer.clone(),
            target.buffer.clone(),
            weights.buffer.clone(),
            target.buffer.clone(),
        ],
        &FloatParams {
            rows,
            input_size: weights.columns,
            output_size: [weights.rows, 0],
            out_stride: [target.columns; 2],
            out_offset: [0; 2],
        },
        Size3::new(weights.rows / FLOAT_OUTPUTS, rows.div_ceil(FLOAT_ROWS), 1),
        GROUP_THREADS,
    ));
    Ok(())
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests {
    use splash_gguf::dequantize_to_vec;

    use super::*;
    use crate::float::{bf16_bits, bf16_round, bf16_to_f32, f16_bits};
    use crate::nvfp4::{Nvfp4Weights, dequantize_nvfp4, nvfp4_blocks};
    use crate::quant::{NVFP4, QuantFormat};
    use crate::reference;

    /// Nine blocks, in splits that are not alike.
    const COLUMNS: u32 = 9 * 256;
    /// A tensor for the wide tile, and one too narrow for it.
    const SEGMENTS: [u32; 2] = [2048, 64];
    const OUTPUTS: usize = 2112;
    const MOST_ROWS: usize = 20;
    /// Rounding of the sums, relative to the magnitude of their terms.
    const SUM_ERROR: f32 = 1e-4;

    /// The 24 high bits of a hash, in [0, 1).
    fn share(at: usize) -> f32 {
        let hash = (at as u32 + 1).wrapping_mul(2_654_435_761);
        ((hash ^ hash >> 15).wrapping_mul(0x2C1B_3C6D) >> 8) as f32 / (1 << 24) as f32
    }

    /// Q4_K blocks, each of one scale and one minimum.
    fn uniform_blocks(count: usize, seed: usize) -> Vec<u8> {
        let block = |index: usize| {
            let share = |at: usize| share(seed + index * 144 + at);
            let [scale, minimum] = [0, 1].map(|at| f16_bits(f64::from(share(at)) / 64.0));
            let [scales, minima] = [2, 3].map(|at| 1 + (share(at) * 63.0) as u8);
            let mut block = [scale.to_le_bytes(), minimum.to_le_bytes()].concat();
            block.extend([scales | (scales >> 4) << 6; 4]);
            block.extend([minima | (minima >> 4) << 6; 4]);
            block.extend([scales & 15 | (minima & 15) << 4; 4]);
            block.extend((16..144).map(|at| (share(at) * 256.0) as u8));
            block
        };
        (0..count).flat_map(block).collect()
    }

    /// NVFP4 blocks of any code and any scale but the NaNs, some negative.
    fn nvfp4(count: usize, seed: usize) -> Vec<u8> {
        let byte = |at: usize| (share(seed + at) * 256.0) as u8;
        let codes: Vec<u8> = (0..count * 128).map(byte).collect();
        // Magnitudes of 2^-6 to 15, or the zero and the least of them.
        let scale = |at: usize| match byte(at + codes.len()) {
            few @ 0..8 => few & 1 | few << 6 & 0x80,
            byte => (8 + byte % 72) | byte & 0x80,
        };
        let scales: Vec<u8> = (0..count * 16).map(scale).collect();
        nvfp4_blocks(Nvfp4Weights {
            codes: &codes,
            scales: &scales,
            tensor_scale: 0.003,
        })
        .unwrap()
    }

    /// What the wide tile takes a block of 256 at a time.
    #[derive(Clone, Copy, Debug)]
    enum Blocks {
        UniformQ4K,
        Nvfp4,
    }

    impl Blocks {
        const ALL: [Self; 2] = [Self::UniformQ4K, Self::Nvfp4];

        fn format(self) -> &'static QuantFormat {
            match self {
                Self::UniformQ4K => QuantFormat::of(TensorType::Q4_K).unwrap(),
                Self::Nvfp4 => &NVFP4,
            }
        }

        fn native(self, count: usize, seed: usize) -> Vec<u8> {
            match self {
                Self::UniformQ4K => uniform_blocks(count, seed),
                Self::Nvfp4 => nvfp4(count, seed),
            }
        }

        fn dense(self, native: &[u8]) -> Vec<f32> {
            match self {
                Self::UniformQ4K => dequantize_to_vec(TensorType::Q4_K, native).unwrap(),
                Self::Nvfp4 => dequantize_nvfp4(native),
            }
        }
    }

    struct Fixture {
        device: Device,
        ops: LinearOps,
        weights: Vec<Planes>,
        /// The weights on the CPU, a row for each output.
        dense: Vec<f32>,
        input: Vec<f32>,
        gates: Vec<f32>,
    }

    impl Fixture {
        fn new(blocks: Blocks) -> Self {
            let device = Device::new().unwrap();
            let format = blocks.format();
            let row_blocks = COLUMNS as usize / 256;
            let native =
                SEGMENTS.map(|rows| blocks.native(rows as usize * row_blocks, rows as usize));
            let planes = |(&rows, native): (&u32, &Vec<u8>)| {
                let staged = native.len();
                let native = native.chunks_exact(staged / rows as usize);
                Planes::of_rows(&device, format, rows, COLUMNS, native, staged).unwrap()
            };
            let weights = SEGMENTS.iter().zip(&native).map(planes).collect();
            let values = |count: usize, scale: f32| {
                let value = |at| bf16_round((share(at) * 2.0 - 1.0) * scale);
                (0..count).map(value).collect()
            };
            Self {
                ops: LinearOps {
                    cores: device.capabilities().gpu_cores,
                    mode: RowMode::Independent,
                },
                weights,
                dense: blocks.dense(&native.concat()),
                input: values(MOST_ROWS * COLUMNS as usize, 1.0),
                gates: values(MOST_ROWS * OUTPUTS, 4.0),
                device,
            }
        }

        /// `values` rows from `first` on, in whole lanes.
        fn lanes(&self, values: &[f32], columns: usize, first: usize, rows: usize) -> Buffer {
            let mut held: Vec<u16> = values[first * columns..][..rows * columns]
                .iter()
                .map(|&v| bf16_bits(v))
                .collect();
            held.resize(rows.next_multiple_of(8) * columns, 0);
            self.device.buffer_with(&held).unwrap()
        }

        /// `rows` rows from `first` on, by their gates or not.
        fn project(&self, dtype: TensorType, gated: bool, first: usize, rows: usize) -> Vec<f32> {
            let segments: Vec<&Planes> = self.weights.iter().collect();
            let shape = Shape::of(&segments).unwrap();
            let tile = self.ops.tile(&segments, shape, rows as u32).unwrap();
            assert!(matches!(tile, LinearTile::Wide { splits: 2.., .. }));
            let size = self
                .ops
                .scratch_size(&segments, OUTPUTS as u32, rows as u32);
            let scratch = LinearScratch::new(&self.device, size.unwrap()).unwrap();
            let values = rows.next_multiple_of(8) * OUTPUTS;
            let bytes = values * if dtype == TensorType::F32 { 4 } else { 2 };
            let output = self.device.buffer(bytes, Storage::Shared).unwrap();
            let input = self.lanes(&self.input, COLUMNS as usize, first, rows);
            let gates = gated.then(|| self.lanes(&self.gates, OUTPUTS, first, rows));
            let target = Target {
                buffer: &output,
                dtype,
                columns: OUTPUTS as u32,
            };
            // Twice: the second run needs the counters the first one left.
            for _ in 0..2 {
                let mut graph = CommandGraph::new();
                let (input, gates) = (Input::Rows(&input), gates.as_ref());
                self.ops
                    .project_gated(
                        &mut graph,
                        &segments,
                        input,
                        gates,
                        target,
                        rows as u32,
                        &scratch,
                    )
                    .unwrap();
                self.device.run(&graph).unwrap();
            }
            let mut values: Vec<f32> = if dtype == TensorType::F32 {
                output.read().unwrap()
            } else {
                let bits: Vec<u16> = output.read().unwrap();
                bits.into_iter().map(bf16_to_f32).collect()
            };
            values.truncate(rows * OUTPUTS);
            values
        }
    }

    #[test]
    fn uniform_blocks_are_loaded_as_such() {
        let device = Device::new().unwrap();
        let format = QuantFormat::of(TensorType::Q4_K).unwrap();
        let mut native = uniform_blocks(64 * 2, 0);
        let is_uniform = |native: &[u8]| {
            let rows = native.chunks_exact(native.len() / 64);
            let planes = Planes::of_rows(&device, format, 64, 512, rows, native.len());
            planes.unwrap().format.is_uniform()
        };
        assert!(is_uniform(&native));
        // The first scale of the last block.
        native[127 * 144 + 4] ^= 1;
        assert!(!is_uniform(&native));
    }

    #[test]
    fn blocks_project_as_their_weights() {
        for blocks in Blocks::ALL {
            let fixture = Fixture::new(blocks);
            let want = reference::project(&fixture.input, &fixture.dense, COLUMNS as usize);
            for rows in [1, 8, MOST_ROWS] {
                let sums = fixture.project(TensorType::F32, false, 0, rows);
                for (at, (&sum, &(value, magnitude))) in sums.iter().zip(&want).enumerate() {
                    let (row, output) = (at / OUTPUTS, at % OUTPUTS);
                    let error = (sum - value).abs();
                    assert!(
                        error <= magnitude * SUM_ERROR,
                        "{blocks:?}, {rows} rows: row {row}, output {output} is {sum}, wanted {value}"
                    );
                }
                let rounded: Vec<f32> = sums.iter().map(|&sum| bf16_round(sum)).collect();
                assert!(fixture.project(TensorType::BF16, false, 0, rows) == rounded);
                let gated = fixture.project(TensorType::BF16, true, 0, rows);
                for ((&got, &value), &gate) in gated.iter().zip(&rounded).zip(&fixture.gates) {
                    let want = value * gate / (1.0 + (-gate).exp());
                    // Rounded before the gate and after it.
                    assert!((got - want).abs() <= want.abs() / 64.0, "{got} for {want}");
                }
            }
        }
    }

    #[test]
    fn a_row_of_blocks_does_not_depend_on_the_others() {
        for blocks in Blocks::ALL {
            let fixture = Fixture::new(blocks);
            for (dtype, gated) in [
                (TensorType::F32, false),
                (TensorType::BF16, false),
                (TensorType::BF16, true),
            ] {
                let all = fixture.project(dtype, gated, 0, MOST_ROWS);
                for row in [0, 7, 8, MOST_ROWS - 1] {
                    let alone = fixture.project(dtype, gated, row, 1);
                    let same = alone == all[row * OUTPUTS..][..OUTPUTS];
                    assert!(same, "{blocks:?}, row {row}");
                }
            }
        }
    }
}
