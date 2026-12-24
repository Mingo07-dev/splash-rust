//! Copies of rows.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/RowCopy.cpp (Apache-2.0; see NOTICE). Changes: columns of whole
//! rows only.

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
    graph.push(dispatch(
        PipelineKey::new("copy_rows_bf16"),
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
