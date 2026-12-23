//! Projections: quantized weights on the decode tiles, float weights as they
//! are.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/Linear.cpp and LinearGguf.cpp (Apache-2.0; see NOTICE).
//! Changes: only the Apple7/8 tiles of up to 32 rows, one tensor a dispatch.

use splash_gguf::TensorType;
use splash_metal::{Buffer, CommandGraph, Device, PipelineKey, Size3, Storage};

use super::{GROUP_THREADS, dispatch};
use crate::quant::TILE_ROWS;
use crate::qwen4::weights::{Floats, Planes};
use crate::selection::{DecodeTile, TABLE_ROWS, decode_tile};
use crate::{ModelError, Result};

/// Outputs a column tile's threadgroup computes.
const COLUMN_OUTPUTS: u32 = 32;
/// Inputs a prepare threadgroup tabulates.
const PREPARE_INPUTS: u32 = 32;
const REGISTER_THREADS: u32 = 128;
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

/// `GgufDecodeParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct RegisterParams {
    input_size: u32,
    splits: u32,
    out_stride: u32,
    out_offset: u32,
    spread: u32,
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

/// Where a projection writes its rows: F32 or BF16, one after another.
#[derive(Clone, Copy)]
pub struct Target<'a> {
    pub buffer: &'a Buffer,
    pub dtype: TensorType,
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
}

/// Dispatches quantized projections on the tile their shape selects.
#[derive(Clone, Copy, Debug)]
pub struct LinearOps {
    /// GPU cores.
    pub cores: u32,
}

impl LinearOps {
    /// The scratch `rows` rows of `weights` need.
    pub fn scratch_size(&self, weights: &Planes, rows: u32) -> Result<ScratchSize> {
        let DecodeTile::Register { lanes, splits } = self.tile(weights, rows)? else {
            return Ok(ScratchSize::default());
        };
        let floats = |count: u32| count as usize * size_of::<f32>();
        let columns = weights.columns;
        let split = splits > 1;
        Ok(ScratchSize {
            table: floats(lanes * TABLE_ROWS * columns),
            sums: floats(lanes * TABLE_ROWS * (columns / 16 + columns / 32)),
            partials: if split {
                floats(splits * lanes * TABLE_ROWS * weights.rows)
            } else {
                0
            },
            counters: if split {
                floats(weights.rows / TILE_ROWS)
            } else {
                0
            },
        })
    }

    /// `target = input * weights` for `rows` bf16 rows. From three rows on the
    /// input and target must hold whole lanes of [`TABLE_ROWS`] rows; what the
    /// rows past `rows` hold is computed and left there.
    pub fn project(
        &self,
        graph: &mut CommandGraph,
        weights: &Planes,
        input: &Buffer,
        target: Target<'_>,
        rows: u32,
        scratch: &LinearScratch,
    ) -> Result<()> {
        let needed = self.scratch_size(weights, rows)?;
        if needed.max(scratch.size) != scratch.size {
            return Err(ModelError::Unsupported(
                "a projection over its scratch".into(),
            ));
        }
        let suffix = if target.is_f32()? { "_f32" } else { "" };
        match self.tile(weights, rows)? {
            DecodeTile::Column => {
                let format = weights.format.id;
                graph.push(dispatch(
                    PipelineKey::with_constants(format!("gguf_column_a{suffix}"), vec![format; 3]),
                    vec![
                        input.clone(),
                        weights.plane0.clone(),
                        weights.plane1_slot(),
                        weights.meta.clone(),
                        target.buffer.clone(),
                        scratch.partials.clone(),
                        scratch.counters.clone(),
                    ],
                    &ColumnParams {
                        rows,
                        input_size: weights.columns,
                        out_stride: weights.rows,
                        out_offset: 0,
                        format,
                        splits: 1,
                    },
                    Size3::linear(weights.rows / COLUMN_OUTPUTS),
                    GROUP_THREADS,
                ));
            }
            DecodeTile::Register { lanes, splits } => {
                let lane_values = (lanes * TABLE_ROWS * weights.columns) as usize;
                if input.len() < lane_values * size_of::<u16>() {
                    return Err(ModelError::Unsupported("an input of partial lanes".into()));
                }
                graph.push(dispatch(
                    PipelineKey::new("decode_linear_gguf_prepare_f"),
                    vec![input.clone(), scratch.table.clone(), scratch.sums.clone()],
                    &weights.columns,
                    Size3::new(weights.columns / PREPARE_INPUTS, lanes, 1),
                    REGISTER_THREADS,
                ));
                let name = weights.format.name;
                graph.push(dispatch(
                    PipelineKey::new(format!("gguf_decode_sgf_{name}_l{lanes}_a{suffix}")),
                    vec![
                        scratch.table.clone(),
                        scratch.sums.clone(),
                        weights.plane0.clone(),
                        weights.plane1_slot(),
                        weights.meta.clone(),
                        target.buffer.clone(),
                        scratch.partials.clone(),
                        scratch.counters.clone(),
                        // The epilogue's operand, which a plain one lacks.
                        target.buffer.clone(),
                    ],
                    &RegisterParams {
                        input_size: weights.columns,
                        splits,
                        out_stride: weights.rows,
                        out_offset: 0,
                        spread: 0,
                    },
                    Size3::new(weights.rows / TILE_ROWS, splits, 1),
                    REGISTER_THREADS,
                ));
            }
        }
        Ok(())
    }

    fn tile(&self, weights: &Planes, rows: u32) -> Result<DecodeTile> {
        decode_tile(
            weights.format,
            rows,
            weights.rows,
            weights.columns,
            self.cores,
        )
        .ok_or_else(|| {
            ModelError::Unsupported(format!(
                "{rows} rows by {} {} x {} weights",
                weights.format.name, weights.rows, weights.columns
            ))
        })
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
            out_stride: [weights.rows; 2],
            out_offset: [0; 2],
        },
        Size3::new(weights.rows / FLOAT_OUTPUTS, rows.div_ceil(FLOAT_ROWS), 1),
        GROUP_THREADS,
    ));
    Ok(())
}
