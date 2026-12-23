//! Rotary position tables.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/RoPE.cpp (Apache-2.0; see NOTICE). Changes: only target rows.

use splash_metal::{Buffer, CommandGraph, PipelineKey, Size3};

use super::{GROUP_THREADS, dispatch};

/// Pairs a target table row holds.
pub const TARGET_PAIRS: u32 = 32;

/// `RopeTableParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct TableParams {
    target_rows: u32,
    draft_rows: u32,
    target_scale: f32,
}

/// The f32 cosines and sines of `rows` rows. `positions` holds three u32 axes
/// a row, which pair `i` takes by `i % 3`; a text row repeats its position.
pub fn target_rope_tables(
    graph: &mut CommandGraph,
    positions: &Buffer,
    inverse_frequencies: &Buffer,
    cosine: &Buffer,
    sine: &Buffer,
    rows: u32,
) {
    // Each target argument, then the draft's, which no draft row reads.
    let buffers = [positions, inverse_frequencies, cosine, sine];
    let order = [0, 0, 1, 1, 2, 3, 2, 3];
    graph.push(dispatch(
        PipelineKey::new("rope_build_tables_precise"),
        order.map(|i| buffers[i].clone()).to_vec(),
        &TableParams {
            target_rows: rows,
            draft_rows: 0,
            target_scale: 1.0,
        },
        Size3::linear((rows * TARGET_PAIRS).div_ceil(GROUP_THREADS)),
        GROUP_THREADS,
    ));
}
