//! What NemoChonk's vision tower does apart from its projections, norms and
//! attention. The patches are row by row over the whole picture.

use splash_metal::{Buffer, CommandGraph, Dispatch, Grid, PipelineKey, Size3};

use super::{GROUP_THREADS, dispatch};
use crate::vision::PatchGrid;

/// Pairs of a head's values, each of which turns by an angle of its own.
pub const TURN_PAIRS: usize = 64;

/// `VisionGridParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct GridParams {
    height: u32,
    width: u32,
}

/// A kernel of the file with a threadgroup for each of `rows` rows of `grid`.
fn push(
    graph: &mut CommandGraph,
    name: &'static str,
    grid: PatchGrid,
    buffers: &[&Buffer],
    rows: u32,
) {
    graph.push(dispatch(
        PipelineKey::new(name),
        buffers.iter().map(|&buffer| buffer.clone()).collect(),
        &GridParams {
            height: grid.height(),
            width: grid.width(),
        },
        Size3::linear(rows),
        GROUP_THREADS,
    ));
}

/// A kernel of the file that needs no grid.
fn push_rows(graph: &mut CommandGraph, name: &'static str, buffers: &[&Buffer], rows: u32) {
    graph.push(Dispatch {
        pipeline: PipelineKey::new(name),
        buffers: buffers.iter().map(|&buffer| buffer.clone()).collect(),
        params: None,
        addressed: Vec::new(),
        grid: Grid::Threadgroups(Size3::linear(rows)),
        threads_per_group: Size3::linear(GROUP_THREADS),
    });
}

/// Leaves the picture's fp32 pixels, from 0 to 255, in bf16 rows of 640
/// values, one a patch.
pub fn raster_patch_rows(
    graph: &mut CommandGraph,
    grid: PatchGrid,
    pixels: &Buffer,
    rows: &Buffer,
) {
    let buffers = [pixels, rows];
    push(
        graph,
        "nemo_vision_patchify",
        grid,
        &buffers,
        grid.patches(),
    );
}

/// Leaves zeros in the patches' fp32 rows of queries and keys.
pub fn clear_heads(graph: &mut CommandGraph, patches: u32, query_key: &Buffer) {
    push_rows(graph, "nemo_vision_clear", &[query_key], patches);
}

/// Turns the heads of the patches' fp32 rows of queries and then keys, in place.
/// `turns` holds for each place along a side the fp32 cosine and sine of
/// [`TURN_PAIRS`] pairs: the first half for a row of the picture, the others for
/// a column.
pub fn raster_turn_heads(
    graph: &mut CommandGraph,
    grid: PatchGrid,
    query_key: &Buffer,
    turns: &Buffer,
) {
    let buffers = [query_key, turns];
    push(graph, "nemo_vision_rope", grid, &buffers, grid.patches());
}

/// Leaves in the bf16 rows `product` the SiLU of the first half of each of
/// `rows` rows of `halves` by the second.
pub fn gate_rows(graph: &mut CommandGraph, rows: u32, halves: &Buffer, product: &Buffer) {
    push_rows(graph, "nemo_vision_gate", &[halves, product], rows);
}

/// Leaves the bf16 rows of each square of patches as one of four times their
/// columns, the squares row by row.
pub fn raster_merge(graph: &mut CommandGraph, grid: PatchGrid, rows: &Buffer, merged: &Buffer) {
    let buffers = [rows, merged];
    push(graph, "nemo_vision_merge", grid, &buffers, grid.squares());
}

/// Leaves the rows of the squares in `output`, the row `line_break` after each
/// of the picture's rows of them but the last.
pub fn break_rows(
    graph: &mut CommandGraph,
    grid: PatchGrid,
    squares: &Buffer,
    line_break: &Buffer,
    output: &Buffer,
) {
    let buffers = [squares, line_break, output];
    let rows = grid.with_breaks().tokens();
    push(graph, "nemo_vision_breaks", grid, &buffers, rows);
}
