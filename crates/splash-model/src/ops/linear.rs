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
    pub(super) fn table(&self) -> [&Buffer; 2] {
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
    /// target. Only on the register and prefill tiles, where there are gates.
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
                if matches!(
                    tile,
                    LinearTile::Register { .. } | LinearTile::Prefill { .. }
                ) && gates.len() >= target.buffer.len() =>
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
        self.decode(&kernel, &self.scratch.table(), splits, REGISTER_THREADS)
    }

    fn wide(&self, lanes: u32, splits: u32) -> Dispatch {
        let format = self.weights.format.name;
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
        self.decode(&kernel, &[input], splits, MMA_THREADS)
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

    fn decode(&self, kernel: &str, inputs: &[&Buffer], splits: u32, threads: u32) -> Dispatch {
        let mut buffers: Vec<Buffer> = inputs.iter().map(|&b| b.clone()).collect();
        buffers.extend(self.weights_to_counters());
        buffers.push(self.operand.clone());
        dispatch(
            PipelineKey::new(format!("gguf_decode_{kernel}_{}", self.ending)),
            buffers,
            &self.decode_params(splits),
            Size3::new(self.weights.rows / TILE_ROWS, splits, 1),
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
