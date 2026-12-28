//! Copies of rows.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/RowCopy.cpp (Apache-2.0; see NOTICE). Changes: columns of whole
//! rows only; from and to fp32 rows too, as in 1.9.1-m1.1 (353ce8f3).

use splash_metal::{Buffer, CommandGraph, PipelineKey, Size3};

use super::{GROUP_THREADS, dispatch};

/// Rows of a buffer: the first one, the values from one to the next, and the
/// column they start at.
#[derive(Clone, Copy, Debug)]
pub struct RowsAt<'a> {
    pub buffer: &'a Buffer,
    pub row: u32,
    pub stride: u32,
    pub column: u32,
}

/// `RowCopyParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct CopyParams {
    rows: u32,
    width: u32,
    source_row: u32,
    source_stride: u32,
    source_column: u32,
    destination_row: u32,
    destination_stride: u32,
    destination_column: u32,
}

/// Copies `rows` rows of `width` bf16 values.
pub fn copy_rows(
    graph: &mut CommandGraph,
    source: RowsAt<'_>,
    destination: RowsAt<'_>,
    rows: u32,
    width: u32,
) {
    copy(graph, "copy_rows_bf16", [source, destination], rows, width);
}

/// Copies `rows` rows of `width` fp32 values of a residual stream, rounded to
/// bf16.
pub fn copy_stream_rows(
    graph: &mut CommandGraph,
    source: RowsAt<'_>,
    destination: RowsAt<'_>,
    rows: u32,
    width: u32,
) {
    let ends = [source, destination];
    copy(graph, "copy_rows_f32_bf16", ends, rows, width);
}

/// Copies `rows` rows of `width` bf16 values over those of a residual stream.
pub fn replace_stream_rows(
    graph: &mut CommandGraph,
    source: RowsAt<'_>,
    destination: RowsAt<'_>,
    rows: u32,
    width: u32,
) {
    let ends = [source, destination];
    copy(graph, "copy_rows_bf16_f32", ends, rows, width);
}

/// `ends`: the source and the destination.
fn copy(
    graph: &mut CommandGraph,
    kernel: &'static str,
    ends: [RowsAt<'_>; 2],
    rows: u32,
    width: u32,
) {
    let [source, destination] = ends;
    graph.push(dispatch(
        PipelineKey::new(kernel),
        vec![source.buffer.clone(), destination.buffer.clone()],
        &CopyParams {
            rows,
            width,
            source_row: source.row,
            source_stride: source.stride,
            source_column: source.column,
            destination_row: destination.row,
            destination_stride: destination.stride,
            destination_column: destination.column,
        },
        Size3::linear((rows * width).div_ceil(GROUP_THREADS)),
        GROUP_THREADS,
    ));
}
