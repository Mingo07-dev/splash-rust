//! The norms of an fp32 residual stream, with fp32 weights: those that read
//! it (epsilon 1e-5) and those that end a sublayer on it (1e-8).
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/ops/Normalization.cpp (Apache-2.0; see NOTICE). Changes: only the norms Muse
//! Glimmer runs on Apple7/8.

use splash_metal::{Buffer, CommandGraph, PipelineKey, Size3};

use super::{GROUP_THREADS, dispatch};

/// The first `rows` rows of an fp32 residual stream.
#[derive(Clone, Copy, Debug)]
pub struct StreamRows<'a> {
    pub buffer: &'a Buffer,
    /// Values of a row, a multiple of 64.
    pub width: u32,
    pub rows: u32,
}

/// Where a kernel leaves its bf16 rows, a projection's input.
#[derive(Clone, Copy, Debug)]
pub struct ProjectionInput<'a> {
    pub rows: &'a Buffer,
    /// The register tile's table of the same rows and the table's sums, where
    /// the projection reads them in the rows' place (`ops::linear`).
    pub table: Option<[&'a Buffer; 2]>,
}

/// Normalizes the stream's rows in place, still in fp32: the embedded tokens.
pub fn norm_tokens(graph: &mut CommandGraph, stream: StreamRows<'_>, weight: &Buffer) {
    let buffers = [stream.buffer, weight, stream.buffer];
    push(graph, "norm_rms_f32_rows_e5_f32", &buffers, stream);
}

/// The stream's rows, normalized.
pub fn norm_stream(
    graph: &mut CommandGraph,
    stream: StreamRows<'_>,
    weight: &Buffer,
    output: ProjectionInput<'_>,
) {
    let name = match output.table {
        Some(_) => "norm_rms_table16f_decode_f32_input_e5_f32",
        None => "norm_rms_f32_input_e5_f32",
    };
    let mut buffers = vec![stream.buffer, weight, output.rows];
    buffers.extend(output.table.into_iter().flatten());
    push(graph, name, &buffers, stream);
}

/// Adds a sublayer's bf16 rows to the stream, normalized by `post`.
pub fn add_residual(
    graph: &mut CommandGraph,
    stream: StreamRows<'_>,
    sublayer: &Buffer,
    post: &Buffer,
) {
    let buffers = [sublayer, post, stream.buffer];
    push(graph, "norm_rms_residual_e8_f32", &buffers, stream);
}

/// [`add_residual`], then [`norm_stream`] of the sums, in one kernel.
/// `weights`: of the norm that ends the sublayer and of the next one's.
pub fn add_residual_and_norm(
    graph: &mut CommandGraph,
    stream: StreamRows<'_>,
    sublayer: &Buffer,
    weights: [&Buffer; 2],
    output: ProjectionInput<'_>,
) {
    let name = match output.table {
        Some(_) => "norm_rms_residual_e8_rms_table16f_decode_e5_f32",
        None => "norm_rms_residual_e8_rms_e5_f32",
    };
    let [post, next] = weights;
    let mut buffers = vec![sublayer, post, stream.buffer, next, output.rows];
    buffers.extend(output.table.into_iter().flatten());
    push(graph, name, &buffers, stream);
}

/// A threadgroup a row.
fn push(graph: &mut CommandGraph, name: &'static str, buffers: &[&Buffer], stream: StreamRows<'_>) {
    graph.push(dispatch(
        PipelineKey::new(name),
        buffers.iter().map(|&b| b.clone()).collect(),
        &stream.width,
        Size3::new(stream.rows, 1, 1),
        GROUP_THREADS,
    ));
}
