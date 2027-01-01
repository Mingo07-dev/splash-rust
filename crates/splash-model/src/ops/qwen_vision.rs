//! What Qwen's vision tower does apart from its projections, norms and
//! attention. The rows are in the order of its reference:
//! the four patches of each merged square after each other.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/ops/Vision.cpp (Apache-2.0; see NOTICE).

use splash_metal::{Buffer, CommandGraph, PipelineKey, Size3};

use super::{GROUP_THREADS, dispatch};
use crate::vision::PatchGrid;

/// Rows of keys and values that the heads' planes hold a multiple of.
const PLANE_ROWS: u32 = 128;

/// Values of a head's queries and keys in their planes, zeros after its own.
pub const QUERY_COLUMNS: u32 = 80;

/// `VisionGridParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct GridParams {
    height: u32,
    width: u32,
}

impl From<PatchGrid> for GridParams {
    fn from(grid: PatchGrid) -> Self {
        Self {
            height: grid.height(),
            width: grid.width(),
        }
    }
}

/// `VisionQkvParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct PlaneParams {
    rows: u32,
    padded: u32,
}

/// Leaves the picture's pixels in bf16 rows of 1536 values, one a patch.
pub fn square_patch_rows(
    graph: &mut CommandGraph,
    grid: PatchGrid,
    pixels: &Buffer,
    rows: &Buffer,
) {
    graph.push(dispatch(
        PipelineKey::new("vision_patchify"),
        vec![pixels.clone(), rows.clone()],
        &GridParams::from(grid),
        Size3::linear(grid.patches()),
        GROUP_THREADS,
    ));
}

/// Leaves each patch's position in the fp32 rows `hidden`, by the bf16 `table`
/// of learned ones, and the cosines and sines that turn its heads in
/// `rotations`: fp32 rows of a head's columns.
pub fn square_patch_positions(
    graph: &mut CommandGraph,
    grid: PatchGrid,
    table: &Buffer,
    hidden: &Buffer,
    [cosines, sines]: [&Buffer; 2],
) {
    graph.push(dispatch(
        PipelineKey::new("vision_prepare_positions"),
        [table, hidden, cosines, sines].map(Buffer::clone).to_vec(),
        &GridParams::from(grid),
        Size3::linear(grid.patches()),
        GROUP_THREADS,
    ));
}

/// Rows that each head's plane of [`split_heads`] holds for `rows` patches.
pub fn plane_rows(rows: u32) -> u32 {
    rows.next_multiple_of(PLANE_ROWS)
}

/// Splits `rows` rows of queries, keys and values into `planes` of each head's
/// [`plane_rows`], the queries and keys turned by the `rotations` and padded to
/// [`QUERY_COLUMNS`]; zeros after the last row.
pub fn split_heads(
    graph: &mut CommandGraph,
    rows: u32,
    query_key_value: &Buffer,
    [cosines, sines]: [&Buffer; 2],
    [queries, keys, values]: [&Buffer; 3],
) {
    let padded = plane_rows(rows);
    graph.push(dispatch(
        PipelineKey::new("vision_qkv_prepare"),
        [query_key_value, cosines, sines, queries, keys, values]
            .map(Buffer::clone)
            .to_vec(),
        &PlaneParams { rows, padded },
        Size3::linear(padded),
        GROUP_THREADS,
    ));
}
