//! The token embedding.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/Embedding.cpp (Apache-2.0; see NOTICE). Changes: only
//! whole tables, not rotated ones.

use splash_metal::{Buffer, CommandGraph, PipelineKey, Size3};

use super::{GROUP_THREADS, dispatch};
use crate::quant::QuantFormat;

/// `GgufEmbedParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedParams {
    rows: u32,
    vocabulary: u32,
    hidden: u32,
}

/// `count` rows of a table as the file stores them, in the blocks of `format`.
#[derive(Clone, Debug)]
pub struct StoredRows {
    pub format: &'static QuantFormat,
    pub buffer: Buffer,
    pub count: u32,
}

/// Gathers the row of each of `rows` u32 tokens from the `hidden` wide `table`
/// into bf16 `output`.
pub fn embed_rows(
    graph: &mut CommandGraph,
    tokens: &Buffer,
    table: &StoredRows,
    output: &Buffer,
    rows: u32,
    hidden: u32,
) {
    let kernel = format!("gguf_embed_{}", table.format.name);
    let buffers = [tokens, &table.buffer, output];
    gather(graph, &kernel, buffers, [rows, table.count, hidden]);
}

/// [`embed_rows`] into fp32 `output`, where the rows are exact.
pub fn embed_rows_f32(
    graph: &mut CommandGraph,
    tokens: &Buffer,
    table: &StoredRows,
    output: &Buffer,
    rows: u32,
    hidden: u32,
) {
    let kernel = format!("gguf_embed_f32_{}", table.format.name);
    let buffers = [tokens, &table.buffer, output];
    gather(graph, &kernel, buffers, [rows, table.count, hidden]);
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
