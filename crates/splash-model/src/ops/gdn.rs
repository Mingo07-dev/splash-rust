//! The gated delta network's recurrence over the rows of a decode step or of a
//! prompt.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/GDN.cpp (`GDN::addDecode` and `GDN::addPrefill`; Apache-2.0; see
//! NOTICE). Changes: only the shape of 32 value heads, fp32 states and eight
//! simdgroups; a decode step's rows are run by a kernel of our own, which gives a
//! row the same bits in any tree.

use splash_gguf::TensorType;
use splash_metal::{Buffer, CommandGraph, Device, PipelineKey, Size3, Storage};

use super::{LinearScratch, MAX_LANES, dispatch};
use crate::qwen4::state::{GdnLayout, GdnPrefill, GdnStep};
use crate::qwen4::weights::GdnWeights;
use crate::{ModelError, Result};

/// Rows, a lane's own or its pending ones, the narrow kernels hold.
const NARROW_ROWS: u32 = 8;
/// Threads of a value head's group: 16 SIMD groups (`kSpineSimdgroups`).
const SPINE_THREADS: u32 = 512;
/// The one shape compiled here: value heads, their joint width, and the
/// queries, keys and values.
const VALUE_HEADS: u32 = 32;
const KEY_HEADS: u32 = 16;
const HEAD: u32 = 128;
const KEY_WIDTH: u32 = KEY_HEADS * HEAD;
const VALUE_WIDTH: u32 = 4096;
const QKV_WIDTH: u32 = 8192;
/// Rows of a head's state one threadgroup of the scan carries
/// (`SPLASH_GDN_SCAN_STATE_ROWS`).
const SCAN_ROWS: u32 = 16;
const PREFILL_THREADS: u32 = 128;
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
    check(weights, layer, layout, step.block.rows(), packed, hidden)?;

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
        PipelineKey::new(format!("verify_gdn_spine{to_table}_vh32_f32{wide}")),
        buffers,
        &params,
        Size3::new(VALUE_HEADS, step.lanes.len() as u32, 1),
        SPINE_THREADS,
    ));
    Ok(())
}

/// What lies between the dispatches of a prompt's recurrence.
#[derive(Clone, Debug)]
pub struct GdnPrefillScratch {
    rows: u32,
    queries: Buffer,
    keys: Buffer,
    values: Buffer,
    decay: Buffer,
    beta: Buffer,
    recurrent: Buffer,
}

impl GdnPrefillScratch {
    /// Scratch for up to `rows` rows.
    pub fn new(device: &Device, rows: u32) -> Result<Self> {
        let private = |columns: u32, bytes: usize| {
            device.buffer((rows * columns) as usize * bytes, Storage::Private)
        };
        Ok(Self {
            rows,
            queries: private(KEY_WIDTH, 2)?,
            keys: private(KEY_WIDTH, 2)?,
            values: private(VALUE_WIDTH, 2)?,
            decay: private(VALUE_HEADS, 4)?,
            beta: private(VALUE_HEADS, 2)?,
            recurrent: private(VALUE_WIDTH, 2)?,
        })
    }
}

/// Runs the `layer`-th GDN layer over a prompt's rows: `packed` and `hidden` as
/// in [`gdn_decode`], but the rows go straight into the state `step` writes.
pub fn gdn_prefill(
    graph: &mut CommandGraph,
    weights: &GdnWeights,
    layer: u32,
    step: &GdnPrefill,
    packed: &Buffer,
    hidden: &Buffer,
    scratch: &GdnPrefillScratch,
) -> Result<()> {
    let GdnPrefill { layout, rows, .. } = step;
    let rows = *rows;
    check(weights, layer, layout, rows, packed, hidden)?;
    if rows > scratch.rows {
        return Err(ModelError::Unsupported(format!(
            "a GDN prompt of {rows} rows over its scratch's {}",
            scratch.rows
        )));
    }
    let index = layer as usize;
    let convolution = |cell: &Buffer| {
        let offset = index * layout.convolution_layer;
        cell.view(offset, layout.convolution_layer)
    };
    let recurrent = |cell: &Buffer| {
        let offset = layout.convolution_state() + index * layout.recurrent_layer;
        cell.view(offset, layout.recurrent_layer)
    };
    let mut push = |kernel: &str, buffers: Vec<Buffer>, params: u32, groups: Size3| {
        let pipeline = PipelineKey::new(format!("prefill_gdn_{kernel}"));
        graph.push(dispatch(
            pipeline,
            buffers,
            &params,
            groups,
            PREFILL_THREADS,
        ));
    };
    push(
        "prepare_vh32",
        vec![
            packed.clone(),
            weights.convolution.buffer.clone(),
            convolution(&step.current)?,
            convolution(&step.next)?,
            scratch.queries.clone(),
            scratch.keys.clone(),
            scratch.values.clone(),
            weights.a.buffer.clone(),
            weights.dt_bias.buffer.clone(),
            scratch.decay.clone(),
            scratch.beta.clone(),
        ],
        rows,
        Size3::linear(rows * KEY_HEADS),
    );
    push(
        "scan_vh32",
        vec![
            scratch.queries.clone(),
            scratch.keys.clone(),
            scratch.values.clone(),
            scratch.decay.clone(),
            scratch.beta.clone(),
            recurrent(&step.current)?,
            recurrent(&step.next)?,
            scratch.recurrent.clone(),
        ],
        rows,
        Size3::linear(VALUE_WIDTH / SCAN_ROWS),
    );
    push(
        "gate_vh32_f32",
        vec![
            scratch.recurrent.clone(),
            packed.clone(),
            weights.norm.buffer.clone(),
            hidden.clone(),
        ],
        TILED_HEADS | SIGMOID_GATE,
        Size3::linear(rows * VALUE_HEADS),
    );
    Ok(())
}

/// Whether the kernels' one shape is the layer's, and the buffers hold the rows.
fn check(
    weights: &GdnWeights,
    layer: u32,
    layout: &GdnLayout,
    rows: u32,
    packed: &Buffer,
    hidden: &Buffer,
) -> Result<()> {
    let holds = |buffer: &Buffer, columns: u32| buffer.len() >= (rows * columns) as usize * 2;
    let fits = weights.qkv.rows == QKV_WIDTH
        && weights.gate.rows == VALUE_WIDTH
        && weights.beta_alpha.rows == 2 * VALUE_HEADS
        && weights.norm.dtype == TensorType::F32
        && (layer as usize) < layout.layers
        && holds(packed, PACKED_STRIDE)
        && holds(hidden, VALUE_WIDTH);
    if !fits {
        return Err(ModelError::Unsupported(format!("GDN layer {layer}")));
    }
    Ok(())
}
