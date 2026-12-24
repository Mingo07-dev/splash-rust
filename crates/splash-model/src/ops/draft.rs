//! The draft's own kernels: its convolutions, and its attention over a ring of
//! context rows and the block it proposes.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/DraftAttention.cpp and DraftConvolution.cpp (Apache-2.0; see
//! NOTICE). Changes: one lane, the draft of 16 query heads over 2 only, and one
//! kernel for a prompt's rows and a decode step's: those kept are its first.

use splash_metal::{Buffer, CommandGraph, Device, Dispatch, Grid, PipelineKey, Size3, Storage};

use super::{GROUP_THREADS, MAX_LANES, dispatch, lane_bindings};
use crate::Result;
use crate::qwen4::weights::Floats;

/// Rows of a proposal: the last token and those proposed after it.
pub const DRAFT_ROWS: u32 = 8;
/// Slots of a context ring: a position's is its remainder.
pub const DRAFT_WINDOW: u32 = 2048;
pub const DRAFT_HEADS: u32 = 16;
pub const DRAFT_KV_HEADS: u32 = 2;
pub const DRAFT_HEAD: u32 = 128;
/// Convolutions around a sublayer, the taps of each and the channels that
/// share a dynamic weight.
pub const CONV_STAGES: u32 = 2;
pub const CONV_TAPS: u32 = 2;
pub const CONV_GROUP: u32 = 16;

/// Query heads of one KV head the attention runs together.
const GROUP_HEADS: u32 = 4;
const QUERY_GROUPS: u32 = DRAFT_HEADS / GROUP_HEADS;
/// Parts the ring's tiles are dealt to.
const SPLITS: u32 = 8;
const SPLIT_THREADS: u32 = 128;

/// `DraftConvBatchParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ConvParams {
    finish: u32,
    hidden: u32,
}

/// `DraftAttentionBatchParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct AttentionParams {
    value_stride: u32,
    lanes: u32,
    splits: u32,
    cache_length: [u32; MAX_LANES],
}

/// `DraftContextParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ContextParams {
    tokens: u32,
    start_position: u32,
}

/// Which of a sublayer's convolutions, by its base weights: the one before it,
/// or the one after it, which adds the rows the sublayer took.
#[derive(Clone, Copy)]
pub enum ConvStage<'a> {
    Before,
    After { residual: &'a Buffer },
}

/// Each channel of the block's rows by its two taps, the row's and the one's
/// before it: a base weight plus that of its channel group in `dynamic`.
pub fn draft_conv(
    graph: &mut CommandGraph,
    input: &Buffer,
    dynamic: &Buffer,
    base: &Floats,
    stage: ConvStage<'_>,
    output: &Buffer,
) {
    let (finish, residual) = match stage {
        ConvStage::Before => (0, input),
        ConvStage::After { residual } => (1, residual),
    };
    let hidden = base.columns;
    graph.push(dispatch(
        PipelineKey::new("draft_conv"),
        vec![
            input.clone(),
            dynamic.clone(),
            base.buffer.clone(),
            residual.clone(),
            output.clone(),
        ],
        &ConvParams { finish, hidden },
        Size3::linear((DRAFT_ROWS * hidden).div_ceil(GROUP_THREADS)),
        GROUP_THREADS,
    ));
}

/// The cosines and sines of a table's rows, one a position.
#[derive(Clone, Copy)]
pub struct Rotation<'a> {
    pub cosine: &'a Buffer,
    pub sine: &'a Buffer,
}

/// One layer's ring of context keys and values, bf16.
#[derive(Clone, Debug)]
pub struct DraftRing {
    /// By KV head, slot and dimension.
    pub keys: Buffer,
    /// By KV head, dimension and slot.
    pub values: Buffer,
}

impl DraftRing {
    pub fn new(device: &Device) -> Result<Self> {
        let bytes = (DRAFT_KV_HEADS * DRAFT_WINDOW * DRAFT_HEAD) as usize * size_of::<u16>();
        Ok(Self {
            keys: device.buffer(bytes, Storage::Shared)?,
            values: device.buffer(bytes, Storage::Shared)?,
        })
    }
}

/// The block's rows in the attention's order.
#[derive(Clone, Debug)]
pub struct DraftAttentionScratch {
    /// Queries by head, then the splits' partials; the attended rows after it.
    pub queries: Buffer,
    pub keys: Buffer,
    pub values: Buffer,
}

impl DraftAttentionScratch {
    pub fn new(device: &Device) -> Result<Self> {
        let bf16 = |heads: u32| (heads * DRAFT_ROWS * DRAFT_HEAD) as usize * size_of::<u16>();
        let rows = GROUP_HEADS * DRAFT_ROWS;
        // A sum of values, a highest score and a sum of weights a row.
        let partial = (rows * (DRAFT_HEAD + 2)) as usize * size_of::<f32>();
        let partials = (QUERY_GROUPS * SPLITS) as usize * partial;
        let shared = |bytes| device.buffer(bytes, Storage::Shared);
        Ok(Self {
            queries: shared(bf16(DRAFT_HEADS) + partials)?,
            keys: shared(bf16(DRAFT_KV_HEADS))?,
            values: shared(bf16(DRAFT_KV_HEADS))?,
        })
    }
}

/// Norms of a layer's query and key heads.
#[derive(Clone, Copy)]
pub struct HeadNorms<'a> {
    pub query: &'a Floats,
    pub key: &'a Floats,
}

/// The block's rows of queries, keys and values attend the ring's last rows
/// before `length` and the block's own up to theirs; the scratch's queries
/// become the rows the output projection takes.
pub fn draft_attention(
    graph: &mut CommandGraph,
    packed: &Buffer,
    norms: HeadNorms<'_>,
    rotation: Rotation<'_>,
    ring: &DraftRing,
    length: u32,
    scratch: &DraftAttentionScratch,
) {
    let DraftAttentionScratch {
        queries,
        keys,
        values,
    } = scratch;
    graph.push(Dispatch {
        pipeline: PipelineKey::new("draft_attention_qkv_q16kv2"),
        buffers: [
            packed,
            queries,
            &norms.query.buffer,
            &norms.key.buffer,
            rotation.cosine,
            rotation.sine,
            keys,
            values,
        ]
        .map(Buffer::clone)
        .to_vec(),
        params: None,
        addressed: Vec::new(),
        grid: Grid::Threadgroups(Size3::linear(DRAFT_ROWS * (DRAFT_HEADS + DRAFT_KV_HEADS))),
        threads_per_group: Size3::linear(GROUP_THREADS),
    });
    let mut cache_length = [0; MAX_LANES];
    cache_length[0] = length;
    let params = AttentionParams {
        value_stride: DRAFT_WINDOW,
        lanes: 1,
        splits: SPLITS,
        cache_length,
    };
    let mut buffers = vec![queries.clone()];
    buffers.extend(lane_bindings(std::slice::from_ref(&ring.keys)));
    buffers.extend(lane_bindings(std::slice::from_ref(&ring.values)));
    buffers.extend([keys.clone(), values.clone()]);
    graph.push(dispatch(
        PipelineKey::new("draft_attention_bf16_split_q16kv2_causal_k64"),
        buffers,
        &params,
        Size3::new(QUERY_GROUPS, 1, SPLITS),
        SPLIT_THREADS,
    ));
    graph.push(dispatch(
        PipelineKey::new("draft_attention_bf16_reduce_q16kv2"),
        vec![queries.clone()],
        &params,
        Size3::new(QUERY_GROUPS, 1, 1),
        GROUP_THREADS,
    ));
}

/// Puts `rows` rows of context keys and values at the positions from `start`
/// on in the ring. Row `i` takes the table's row `i`; at most a ring of rows.
pub fn draft_context(
    graph: &mut CommandGraph,
    packed: &Buffer,
    key_norm: &Floats,
    rotation: Rotation<'_>,
    ring: &DraftRing,
    start: u32,
    rows: u32,
) {
    graph.push(dispatch(
        PipelineKey::new("prefill_draft_context_kv_kv2"),
        vec![
            packed.clone(),
            key_norm.buffer.clone(),
            rotation.cosine.clone(),
            rotation.sine.clone(),
            ring.keys.clone(),
            ring.values.clone(),
        ],
        &ContextParams {
            tokens: rows,
            start_position: start,
        },
        Size3::linear(rows * DRAFT_KV_HEADS),
        GROUP_THREADS,
    ));
}
