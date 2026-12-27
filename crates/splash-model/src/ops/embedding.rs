//! The token embedding.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/Embedding.cpp (Apache-2.0; see NOTICE). Changes: only IQ4_NL
//! and Q4_K rows.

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
    let sizes = [rows, vocabulary, hidden];
    gather(graph, "gguf_embed_iq4nl", [tokens, weights, output], sizes);
}

/// [`embed_iq4_nl`] from Q4_K `weights`.
pub fn embed_q4_k(
    graph: &mut CommandGraph,
    tokens: &Buffer,
    weights: &Buffer,
    output: &Buffer,
    rows: u32,
    vocabulary: u32,
    hidden: u32,
) {
    let sizes = [rows, vocabulary, hidden];
    gather(graph, "gguf_embed_q4k", [tokens, weights, output], sizes);
}

/// [`embed_q4_k`] into fp32 `output`, where the rows are exact.
pub fn embed_q4_k_f32(
    graph: &mut CommandGraph,
    tokens: &Buffer,
    weights: &Buffer,
    output: &Buffer,
    rows: u32,
    vocabulary: u32,
    hidden: u32,
) {
    let sizes = [rows, vocabulary, hidden];
    gather(
        graph,
        "gguf_embed_f32_q4k",
        [tokens, weights, output],
        sizes,
    );
}

fn gather(graph: &mut CommandGraph, kernel: &str, buffers: [&Buffer; 3], sizes: [u32; 3]) {
    let [rows, vocabulary, hidden] = sizes;
    graph.push(dispatch(
        PipelineKey::new(kernel),
        buffers.map(Buffer::clone).to_vec(),
        &EmbedParams {
            rows,
            vocabulary,
            hidden,
        },
        Size3::linear((rows * hidden).div_ceil(GROUP_THREADS)),
        GROUP_THREADS,
    ));
}
