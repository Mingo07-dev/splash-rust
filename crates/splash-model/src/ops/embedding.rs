//! The token embedding.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/Embedding.cpp (Apache-2.0; see NOTICE). Changes: only IQ4_NL rows.

use splash_metal::{Buffer, CommandGraph, PipelineKey, Size3};

use super::{GROUP_THREADS, dispatch};

/// `GgufEmbedParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedParams {
    rows: u32,
    vocabulary: u32,
    hidden: u32,
}

/// Gathers the row of each of `rows` u32 tokens from IQ4_NL `weights` as
/// stored into bf16 `output`.
pub fn embed_iq4_nl(
    graph: &mut CommandGraph,
    tokens: &Buffer,
    weights: &Buffer,
    output: &Buffer,
    rows: u32,
    vocabulary: u32,
    hidden: u32,
) {
    graph.push(dispatch(
        PipelineKey::new("gguf_embed_iq4nl"),
        vec![tokens.clone(), weights.clone(), output.clone()],
        &EmbedParams {
            rows,
            vocabulary,
            hidden,
        },
        Size3::linear((rows * hidden).div_ceil(GROUP_THREADS)),
        GROUP_THREADS,
    ));
}
