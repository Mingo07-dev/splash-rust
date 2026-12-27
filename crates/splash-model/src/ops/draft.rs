//! The draft's own kernels: its convolutions, and its attention over a ring of
//! context rows and the block it proposes.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/DraftAttention.cpp and DraftConvolution.cpp, and the epsilon of
//! 1e-5 from those of 1.9.1-m1.1 (353ce8f3; Apache-2.0; see NOTICE). Changes:
//! one lane, and one kernel for a prompt's rows and a decode step's: those kept
//! are its first.

use splash_metal::{Buffer, CommandGraph, Device, Dispatch, Grid, PipelineKey, Size3, Storage};

use super::{GROUP_THREADS, MAX_LANES, NormEpsilon, dispatch, lane_bindings};
use crate::planes::Floats;
use crate::{ModelError, Result};

/// Rows of a proposal: the last token and those proposed after it.
pub const DRAFT_ROWS: u32 = 8;
/// Slots of a context ring: a position's is its remainder.
pub const DRAFT_WINDOW: u32 = 2048;
pub const DRAFT_HEAD: u32 = 128;
/// Convolutions around a sublayer, the taps of each and the channels that
/// share a dynamic weight.
pub const CONV_STAGES: u32 = 2;
pub const CONV_TAPS: u32 = 2;
pub const CONV_GROUP: u32 = 16;

/// Query heads of one KV head the attention runs together.
const GROUP_HEADS: u32 = 4;
/// Parts the ring's tiles are dealt to, twice as many where they would leave
/// cores without one.
const SPLITS: u32 = 4;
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

/// The block's rows in the attention's order.
#[derive(Clone, Debug)]
pub struct DraftAttentionScratch {
    /// Queries by head, then the splits' partials; the attended rows after it.
    pub queries: Buffer,
    pub keys: Buffer,
    pub values: Buffer,
}

/// Norms of a layer's query and key heads.
#[derive(Clone, Copy)]
pub struct HeadNorms<'a> {
    pub query: &'a Floats,
    pub key: &'a Floats,
}

/// What a draft's config makes of its attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftHeads {
    /// Of [`DRAFT_HEAD`] values each.
    pub query: u32,
    pub kv: u32,
    /// Whether a row of the block attends only those of it up to its own.
    pub causal: bool,
    /// Of the norms of its queries and keys.
    pub epsilon: NormEpsilon,
}

/// What ends the names of the kernels for a number of heads.
#[derive(Clone, Copy, Debug)]
struct HeadsSuffix {
    all: &'static str,
    /// Of those that read the KV heads alone.
    kv: &'static str,
}

impl DraftHeads {
    /// Refuses heads that no kernels are compiled for.
    pub(crate) fn check(&self) -> Result<()> {
        self.suffix().map(|_| ())
    }

    fn suffix(&self) -> Result<HeadsSuffix> {
        match (self.query, self.kv, self.epsilon) {
            (32, 8, _) => Ok(HeadsSuffix { all: "", kv: "" }),
            (16, 2, NormEpsilon::E6) => Ok(HeadsSuffix {
                all: "_q16kv2",
                kv: "_kv2",
            }),
            (query, kv, epsilon) => Err(ModelError::Unsupported(format!(
                "a draft of {query} query heads over {kv} with an epsilon of {:e}",
                epsilon.value()
            ))),
        }
    }
}

/// A draft's attention on the kernels compiled for its heads.
#[derive(Clone, Copy, Debug)]
pub struct DraftAttention {
    heads: DraftHeads,
    suffix: HeadsSuffix,
    /// Query heads run by [`GROUP_HEADS`].
    groups: u32,
    splits: u32,
}

impl DraftAttention {
    /// The attention of `heads` on a GPU of `cores`.
    pub fn new(heads: DraftHeads, cores: u32) -> Result<Self> {
        let groups = heads.query / GROUP_HEADS;
        let few = groups * SPLITS < cores;
        Ok(Self {
            suffix: heads.suffix()?,
            heads,
            groups,
            splits: if few { 2 * SPLITS } else { SPLITS },
        })
    }

    pub fn ring(&self, device: &Device) -> Result<DraftRing> {
        let bytes = bf16_heads(self.heads.kv, DRAFT_WINDOW);
        Ok(DraftRing {
            keys: device.buffer(bytes, Storage::Shared)?,
            values: device.buffer(bytes, Storage::Shared)?,
        })
    }

    pub fn scratch(&self, device: &Device) -> Result<DraftAttentionScratch> {
        let rows = GROUP_HEADS * DRAFT_ROWS;
        // A sum of values, a highest score and a sum of weights a row.
        let partial = (rows * (DRAFT_HEAD + 2)) as usize * size_of::<f32>();
        let partials = (self.groups * self.splits) as usize * partial;
        let shared = |bytes| device.buffer(bytes, Storage::Shared);
        Ok(DraftAttentionScratch {
            queries: shared(bf16_heads(self.heads.query, DRAFT_ROWS) + partials)?,
            keys: shared(bf16_heads(self.heads.kv, DRAFT_ROWS))?,
            values: shared(bf16_heads(self.heads.kv, DRAFT_ROWS))?,
        })
    }

    /// The block's rows of queries, keys and values attend the ring's last rows
    /// before `length` and the block's own, of a causal draft up to theirs; the
    /// scratch's queries become the rows the output projection takes.
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &self,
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
        let (heads, suffix) = (self.heads, self.suffix.all);
        let epsilon = heads.epsilon.suffix();
        graph.push(Dispatch {
            pipeline: PipelineKey::new(format!("draft_attention_qkv{suffix}{epsilon}")),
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
            grid: Grid::Threadgroups(Size3::linear(DRAFT_ROWS * (heads.query + heads.kv))),
            threads_per_group: Size3::linear(GROUP_THREADS),
        });
        let mut cache_length = [0; MAX_LANES];
        cache_length[0] = length;
        let params = AttentionParams {
            value_stride: DRAFT_WINDOW,
            lanes: 1,
            splits: self.splits,
            cache_length,
        };
        let mut buffers = vec![queries.clone()];
        buffers.extend(lane_bindings(std::slice::from_ref(&ring.keys)));
        buffers.extend(lane_bindings(std::slice::from_ref(&ring.values)));
        buffers.extend([keys.clone(), values.clone()]);
        let causal = if heads.causal { "_causal" } else { "" };
        graph.push(dispatch(
            PipelineKey::new(format!("draft_attention_bf16_split{suffix}{causal}_k64")),
            buffers,
            &params,
            Size3::new(self.groups, 1, self.splits),
            SPLIT_THREADS,
        ));
        graph.push(dispatch(
            PipelineKey::new(format!("draft_attention_bf16_reduce{suffix}")),
            vec![queries.clone()],
            &params,
            Size3::new(self.groups, 1, 1),
            GROUP_THREADS,
        ));
    }

    /// Puts `rows` rows of context keys and values at the positions from `start`
    /// on in the ring. Row `i` takes the table's row `i`; at most a ring of rows.
    #[allow(clippy::too_many_arguments)]
    pub fn follow(
        &self,
        graph: &mut CommandGraph,
        packed: &Buffer,
        key_norm: &Floats,
        rotation: Rotation<'_>,
        ring: &DraftRing,
        start: u32,
        rows: u32,
    ) {
        let (suffix, epsilon) = (self.suffix.kv, self.heads.epsilon.suffix());
        graph.push(dispatch(
            PipelineKey::new(format!("prefill_draft_context_kv{suffix}{epsilon}")),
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
            Size3::linear(rows * self.heads.kv),
            GROUP_THREADS,
        ));
    }
}

/// Bytes of `rows` rows of as many `heads`.
fn bf16_heads(heads: u32, rows: u32) -> usize {
    (heads * rows * DRAFT_HEAD) as usize * size_of::<u16>()
}

#[cfg(test)]
mod tests {
    use super::*;

    const M6: DraftHeads = DraftHeads {
        query: 16,
        kv: 2,
        causal: true,
        epsilon: NormEpsilon::E6,
    };
    const GLIMMER: DraftHeads = DraftHeads {
        query: 32,
        kv: 8,
        causal: false,
        epsilon: NormEpsilon::E5,
    };

    #[test]
    fn the_ring_is_dealt_to_more_parts_where_cores_would_wait() {
        let splits = |heads, cores| DraftAttention::new(heads, cores).unwrap().splits;
        assert_eq!([16, 24, 32].map(|cores| splits(M6, cores)), [4, 8, 8]);
        let glimmer = [24, 32, 38].map(|cores| splits(GLIMMER, cores));
        assert_eq!(glimmer, [4, 4, 8]);
    }

    #[test]
    fn heads_without_kernels_are_refused() {
        let refused = [
            DraftHeads { kv: 4, ..M6 },
            DraftHeads {
                query: 64,
                ..GLIMMER
            },
            DraftHeads {
                epsilon: NormEpsilon::E5,
                ..M6
            },
        ];
        for heads in refused {
            assert!(DraftAttention::new(heads, 32).is_err(), "{heads:?}");
        }
    }
}
