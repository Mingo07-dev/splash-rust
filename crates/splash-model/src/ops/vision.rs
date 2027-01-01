//! What Muse Glimmer's vision tower does apart from its projections and norms:
//! its patches, their positions, its attention and the merge of its rows. The
//! rows are in the order of [`PatchGrid`].
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/ops/MuseGlimmerVision.cpp and DenseAttention.cpp (Apache-2.0; see
//! NOTICE). Changes: pictures alone, no video; only the Apple7/8 tile of the
//! attention, a part of the heads at a time.

use std::ops::Range;

use splash_metal::{Buffer, CommandGraph, Dispatch, Grid, PipelineKey, Size3};

use super::{GROUP_THREADS, RowsAt, dispatch};
use crate::vision::PatchGrid;
use crate::{ModelError, Result};

/// Rows a threadgroup of the attention computes.
const ATTENTION_ROWS: u32 = 64;
/// Rows of keys and values that it reads at once.
const KEY_ROWS: u32 = 32;
/// What the values of a query and of a key are padded to a multiple of.
const HEAD_STEP: u32 = 16;
/// Values of a head whose kernel takes fp32 queries and keys: NemoChonk's, some
/// rows of which bf16 ones move far from the model's.
const WIDE_HEAD: u32 = 128;
/// What the kernel's loads need of the start of its buffers.
const ATTENTION_ALIGNMENT: usize = 16;

/// `VisionGridParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct GridParams {
    height: u32,
    width: u32,
}

/// `MuseGlimmerGridParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct FrameParams {
    height: u32,
    width: u32,
    frames: u32,
    pool: u32,
}

impl FrameParams {
    /// Of a picture: one frame, whose patches are not pooled.
    fn picture(grid: PatchGrid) -> Self {
        Self {
            height: grid.height(),
            width: grid.width(),
            frames: 1,
            pool: 1,
        }
    }
}

/// Leaves the picture's pixels in bf16 rows of `PATCH_COLUMNS`, one a patch.
pub fn patch_rows(graph: &mut CommandGraph, grid: PatchGrid, pixels: &Buffer, rows: &Buffer) {
    graph.push(dispatch(
        PipelineKey::new("muse_glimmer_vision_patchify"),
        vec![pixels.clone(), rows.clone()],
        &FrameParams::picture(grid),
        Size3::linear(grid.patches()),
        GROUP_THREADS,
    ));
}

/// Leaves each patch's position in the fp32 rows `hidden`, by the bf16 `table`
/// of learned ones, and the cosines and sines that turn its heads in
/// `rotations`: fp32 rows of a head's columns.
pub fn patch_positions(
    graph: &mut CommandGraph,
    grid: PatchGrid,
    table: &Buffer,
    hidden: &Buffer,
    rotations: [&Buffer; 2],
) {
    let [cosines, sines] = rotations;
    graph.push(dispatch(
        PipelineKey::new("muse_glimmer_vision_prepare_positions"),
        [table, hidden, cosines, sines].map(Buffer::clone).to_vec(),
        &GridParams {
            height: grid.height(),
            width: grid.width(),
        },
        Size3::linear(grid.patches()),
        GROUP_THREADS,
    ));
}

/// Turns the heads of `patches` rows of queries and then keys, in place.
pub fn turn_heads(
    graph: &mut CommandGraph,
    patches: u32,
    query_key: &Buffer,
    rotations: [&Buffer; 2],
) {
    let [cosines, sines] = rotations;
    graph.push(Dispatch {
        pipeline: PipelineKey::new("muse_glimmer_vision_rope"),
        buffers: [query_key, cosines, sines].map(Buffer::clone).to_vec(),
        params: None,
        addressed: Vec::new(),
        grid: Grid::Threadgroups(Size3::linear(patches)),
        threads_per_group: Size3::linear(GROUP_THREADS),
    });
}

/// Leaves the bf16 rows of each square of patches as one of four times their
/// columns, the squares row by row.
pub fn merge_patches(graph: &mut CommandGraph, grid: PatchGrid, rows: &Buffer, merged: &Buffer) {
    graph.push(dispatch(
        PipelineKey::new("muse_glimmer_vision_merge"),
        vec![rows.clone(), merged.clone()],
        &FrameParams::picture(grid),
        Size3::linear(grid.squares()),
        GROUP_THREADS,
    ));
}

/// `DenseAttentionParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct AttentionParams {
    rows: u32,
    scale: f32,
    /// Of queries, keys, values and outputs.
    head_strides: [u32; 4],
    row_strides: [u32; 4],
}

/// The rows of an attention in heads of `head` values, bf16 but for the queries
/// and keys of the heads of [`WIDE_HEAD`], which are fp32. Queries and keys have
/// zeros after them up to a multiple of 16.
#[derive(Clone, Copy, Debug)]
pub struct HeadRows<'a> {
    pub head: u32,
    /// From a head's values to the next one's, of queries, keys, values and
    /// output.
    pub head_strides: [u32; 4],
    pub queries: RowsAt<'a>,
    /// With those after them up to a multiple of 32, as the values: they must
    /// be finite.
    pub keys: RowsAt<'a>,
    pub values: RowsAt<'a>,
    pub output: RowsAt<'a>,
}

/// Runs the `heads` over `rows` rows that all see each other.
pub fn attend_heads(
    graph: &mut CommandGraph,
    at: HeadRows<'_>,
    rows: u32,
    heads: Range<u32>,
) -> Result<()> {
    let ends = [at.queries, at.keys, at.values, at.output];
    let read = rows.next_multiple_of(KEY_ROWS);
    let padded = at.head.next_multiple_of(HEAD_STEP);
    let query_key = if at.head == WIDE_HEAD {
        size_of::<f32>()
    } else {
        size_of::<u16>()
    };
    let sizes = [query_key, query_key, size_of::<u16>(), size_of::<u16>()];
    let extents = [
        [rows, padded],
        [read, padded],
        [read, at.head],
        [rows, at.head],
    ];
    let mut buffers = Vec::with_capacity(ends.len());
    for (i, end) in ends.iter().enumerate() {
        let part = from_head(end, at.head_strides[i], extents[i], sizes[i], &heads)?;
        buffers.push(part);
    }
    graph.push(dispatch(
        PipelineKey::new(format!("dense_attention_mma_{}", at.head)),
        buffers,
        &AttentionParams {
            rows,
            scale: (at.head as f32).sqrt().recip(),
            head_strides: at.head_strides,
            row_strides: ends.map(|end| end.stride),
        },
        Size3::new(rows.div_ceil(ATTENTION_ROWS), heads.len() as u32, 1),
        GROUP_THREADS,
    ));
    Ok(())
}

/// `at` from the first of its `heads` on, each `head_stride` values after the
/// one before, of `size` bytes; an error where it has fewer than `rows` rows of
/// `width` values of the last.
fn from_head(
    at: &RowsAt<'_>,
    head_stride: u32,
    [rows, width]: [u32; 2],
    size: usize,
    heads: &Range<u32>,
) -> Result<Buffer> {
    let place = |row: u32, head: u32| {
        row as usize * at.stride as usize
            + at.column as usize
            + head as usize * head_stride as usize
    };
    let first = place(at.row, heads.start) * size;
    let end = (place(at.row + rows - 1, heads.end - 1) + width as usize) * size;
    if end > at.buffer.len() || !first.is_multiple_of(ATTENTION_ALIGNMENT) {
        let refused = format!("heads {heads:?} of {rows} rows");
        return Err(ModelError::Unsupported(refused));
    }
    Ok(at.buffer.view(first, at.buffer.len() - first)?)
}
