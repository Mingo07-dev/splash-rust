//! The gated delta network's recurrence over a decode step's rows.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/GDN.cpp (`GDN::addDecode`; Apache-2.0; see NOTICE). Changes: only
//! the shape of 32 value heads, fp32 states and eight simdgroups.

use splash_gguf::TensorType;
use splash_metal::{Buffer, CommandGraph, PipelineKey, Size3};

use super::{GROUP_THREADS, LinearScratch, MAX_LANES, dispatch};
use crate::qwen4::state::GdnStep;
use crate::qwen4::weights::GdnWeights;
use crate::{ModelError, Result};

/// Rows, a lane's own or its pending ones, the narrow kernels hold.
const NARROW_ROWS: u32 = 8;
/// The one shape compiled here: value heads, their joint width, and the
/// queries, keys and values.
const VALUE_HEADS: u32 = 32;
const VALUE_WIDTH: u32 = 4096;
const QKV_WIDTH: u32 = 8192;
/// Columns from one packed row to the next: the kernels' rows end in padding.
pub const PACKED_STRIDE: u32 = 12544;

const _: () = assert!(PACKED_STRIDE >= QKV_WIDTH + VALUE_WIDTH + 2 * VALUE_HEADS);

/// The output has one repeat of all key heads after another.
const TILED_HEADS: u32 = 1;
const SIGMOID_GATE: u32 = 2;

/// `GDNDecodeBatchParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct DecodeParams {
    flags: u32,
    layer: u32,
    convolution_layer: u64,
    recurrent_layer: u64,
    convolution_state: u64,
    pending_tape: [u64; MAX_LANES],
    step_tape: [u64; MAX_LANES],
    pending_path: [u32; MAX_LANES],
}

const _: () = assert!(size_of::<DecodeParams>() == 192);

/// Runs the `layer`-th GDN layer over the step's rows: from bf16 `packed` rows
/// (queries, keys, values, gate, beta, alpha), [`PACKED_STRIDE`] apart, to bf16
/// `hidden` rows, which it also tabulates in `table` for the output
/// projection's register tile.
pub fn gdn_decode(
    graph: &mut CommandGraph,
    weights: &GdnWeights,
    layer: u32,
    step: &GdnStep,
    packed: &Buffer,
    hidden: &Buffer,
    table: Option<&LinearScratch>,
) -> Result<()> {
    let layout = &step.layout;
    let rows = step.block.rows() as usize;
    let fits = weights.qkv.rows == QKV_WIDTH
        && weights.gate.rows == VALUE_WIDTH
        && weights.beta_alpha.rows == 2 * VALUE_HEADS
        && weights.norm.dtype == TensorType::F32
        && (layer as usize) < layout.layers
        && packed.len() >= rows * PACKED_STRIDE as usize * 2
        && hidden.len() >= rows * VALUE_WIDTH as usize * 2;
    if !fits {
        return Err(ModelError::Unsupported(format!("GDN layer {layer}")));
    }

    let mut params = DecodeParams {
        flags: TILED_HEADS | SIGMOID_GATE,
        layer,
        convolution_layer: layout.convolution_layer as u64,
        recurrent_layer: layout.recurrent_layer as u64,
        convolution_state: layout.convolution_state() as u64,
        pending_tape: [0; MAX_LANES],
        step_tape: [0; MAX_LANES],
        pending_path: [0; MAX_LANES],
    };
    let mut most = 0;
    for (i, (lane, block)) in step.lanes.iter().zip(step.block.lanes()).enumerate() {
        let tape = |slot: usize| (slot + layer as usize * layout.tape_layer) as u64;
        params.pending_tape[i] = tape(lane.pending_slot);
        params.step_tape[i] = tape(lane.step_slot);
        params.pending_path[i] = lane.pending_path;
        most = most.max(block.rows).max(lane.pending_path.count_ones());
    }

    let mut buffers = vec![packed.clone(), weights.convolution.buffer.clone()];
    // Lanes the step lacks bind the first one's cells.
    let lanes = |i: usize| step.lanes.get(i).unwrap_or(&step.lanes[0]);
    buffers.extend((0..MAX_LANES).map(|i| lanes(i).current.clone()));
    buffers.extend((0..MAX_LANES).map(|i| lanes(i).next.clone()));
    buffers.extend([
        step.tape.clone(),
        weights.a.buffer.clone(),
        weights.dt_bias.buffer.clone(),
        weights.norm.buffer.clone(),
        hidden.clone(),
        step.block.tree.clone(),
        step.block.lane_rows.clone(),
    ]);
    if let Some(scratch) = table {
        buffers.extend(scratch.table().map(Buffer::clone));
    }
    let to_table = if table.is_some() { "_table16f" } else { "" };
    let wide = if most > NARROW_ROWS { "_r16" } else { "" };
    graph.push(dispatch(
        PipelineKey::new(format!("verify_gdn_fused{to_table}_vh32_f32{wide}")),
        buffers,
        &params,
        Size3::new(VALUE_HEADS, step.lanes.len() as u32, 1),
        GROUP_THREADS,
    ));
    Ok(())
}
