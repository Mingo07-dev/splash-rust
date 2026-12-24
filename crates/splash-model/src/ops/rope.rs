//! Rotary position tables.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/RoPE.cpp (Apache-2.0; see NOTICE). Changes: target and draft tables apart.

use splash_metal::{Buffer, CommandGraph, PipelineKey, Size3};

use super::{GROUP_THREADS, dispatch};

/// Pairs a target table row holds.
pub const TARGET_PAIRS: u32 = 32;
/// Pairs a draft table row holds.
pub const DRAFT_PAIRS: u32 = 64;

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
    let tables = [positions, inverse_frequencies, cosine, sine];
    let params = TableParams {
        target_rows: rows,
        draft_rows: 0,
        target_scale: 1.0,
    };
    build_tables(graph, tables, &params, rows * TARGET_PAIRS);
}

/// The f32 cosines and sines of `rows` draft rows, a u32 position each.
pub fn draft_rope_tables(
    graph: &mut CommandGraph,
    positions: &Buffer,
    inverse_frequencies: &Buffer,
    cosine: &Buffer,
    sine: &Buffer,
    rows: u32,
) {
    let tables = [positions, inverse_frequencies, cosine, sine];
    let params = TableParams {
        target_rows: 0,
        draft_rows: rows,
        target_scale: 1.0,
    };
    build_tables(graph, tables, &params, rows * DRAFT_PAIRS);
}

/// `tables`: positions, frequencies, cosines and sines.
fn build_tables(graph: &mut CommandGraph, tables: [&Buffer; 4], params: &TableParams, pairs: u32) {
    // Each target argument beside the draft's: the one of no rows is not read.
    let order = [0, 0, 1, 1, 2, 3, 2, 3];
    graph.push(dispatch(
        PipelineKey::new("rope_build_tables_precise"),
        order.map(|i| tables[i].clone()).to_vec(),
        params,
        Size3::linear(pairs.div_ceil(GROUP_THREADS)),
        GROUP_THREADS,
    ));
}
