//! Kernel dispatches of the graph's operations: each function appends to a
//! command graph, whose dispatches see the writes of those before them.

mod attention;
mod block;
mod copy;
mod dense;
mod dense_attention;
mod draft;
mod embedding;
mod gdn;
mod gdp;
mod hyper;
mod indexer;
mod latent_moe;
mod linear;
mod logits;
mod moe;
mod nemo_vision;
mod ngram;
mod normalization;
mod qwen_vision;
mod rope;
mod sampling;
mod selector;
mod sparse_attention;
mod stream_norm;
mod tree;
mod vision;
mod wide_residual;

pub(crate) use attention::KvLayer;
pub use attention::{
    ATTENTION_PACKED, AttentionScratch, BlockLists, attention_block_lists, attention_commit,
    attention_rows,
};
pub use block::{Block, MAX_BLOCK_ROWS, MAX_PROMPT_ROWS};
pub use copy::{RowsAt, copy_rows, copy_stream_rows, replace_stream_rows};
pub use dense::{DenseOps, Epilogue, dense_rows};
pub(crate) use dense_attention::dense_attention_commit;
pub use dense_attention::{
    DENSE_ATTENTION_PACKED, DenseAttentionScratch, DenseAttentionSize, dense_attention,
};
pub use draft::{
    CONV_GROUP, CONV_STAGES, CONV_TAPS, ConvStage, DRAFT_HEAD, DRAFT_ROWS, DRAFT_WINDOW,
    DraftAttention, DraftAttentionScratch, DraftHeads, DraftRing, HeadNorms, Rotation, draft_conv,
};
pub use embedding::{embed_iq4_nl, embed_q4_k, embed_q4_k_f32};
pub use gdn::{GdnPrefillScratch, PACKED_STRIDE, gdn_decode, gdn_prefill};
pub use gdp::{GDP_DECODE_ROWS, GdpScratch, gdp, gdp_decode};
pub use hyper::{FusedScratch, HyperMix, HyperOps, HyperScratch};
pub use indexer::{
    SelectionScratch, indexer_commit, indexer_pool, indexer_project, indexer_project_pool,
    indexer_prompt, indexer_select, indexer_select_rows, prompt_score_rows,
};
pub use latent_moe::{LatentMoe, LatentMoeScratch};
pub use linear::{
    Input, InputTable, LinearOps, LinearScratch, ScratchSize, Target, float_projection,
};
pub use logits::{LogitFinish, finish_logits};
pub use moe::{MoePlan, MoeScratch, moe_combine, moe_experts, moe_route};
pub use nemo_vision::{
    TURN_PAIRS, break_rows, clear_heads, gate_rows, raster_merge, raster_patch_rows,
    raster_turn_heads,
};
pub use ngram::{ngram_commit, ngram_convolution, ngram_gate};
pub use normalization::{NormEpsilon, layer_norm, layer_norm_stream, rms_norm, rms_norm_with};
pub use qwen_vision::{
    QUERY_COLUMNS, plane_rows, split_heads, square_patch_positions, square_patch_rows,
};
pub use rope::{DRAFT_PAIRS, TARGET_PAIRS, draft_rope_tables, target_rope_tables};
pub use sampling::{
    Drawn, Guesses, LaneRows, MAX_LANES, PENALTY_COUNT, PENALTY_PROMPT, SamplingScratch, select,
    verify,
};
pub use selector::{
    CANDIDATES, Columns, Lattice, PROPOSED, SELECTOR_RANK, SelectorScratch, draft_select,
};
pub use sparse_attention::{
    SparseScratch, attend_keys, layer_norm_rows, select_keys, selects, store_keys,
};
pub use stream_norm::{
    ProjectionInput, StreamRows, add_residual, add_residual_and_norm, norm_stream, norm_tokens,
};
pub use tree::{Tree, path_rows};
pub use vision::{HeadRows, attend_heads, merge_patches, patch_positions, patch_rows, turn_heads};
pub use wide_residual::{WideRead, WideRows, WideWrite, clamped_square};

use splash_metal::{Buffer, Dispatch, Grid, PipelineKey, Size3};

/// Threads of the kernels' usual threadgroup.
const GROUP_THREADS: u32 = 256;

/// A binding for each lane a kernel may take: those the step lacks repeat the
/// first one's.
fn lane_bindings(lanes: &[Buffer]) -> [Buffer; MAX_LANES] {
    std::array::from_fn(|i| lanes.get(i).unwrap_or(&lanes[0]).clone())
}

/// A dispatch of `groups` threadgroups of `threads` threads.
fn dispatch<P: Copy>(
    pipeline: PipelineKey,
    buffers: Vec<Buffer>,
    params: &P,
    groups: Size3,
    threads: u32,
) -> Dispatch {
    Dispatch {
        pipeline,
        buffers,
        params: Some(Dispatch::params_bytes(params)),
        addressed: Vec::new(),
        grid: Grid::Threadgroups(groups),
        threads_per_group: Size3::linear(threads),
    }
}
