//! The gated attention over a decode step's rows and the pages before them.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/PagedAttention.cpp and runtime/ops/AttentionPlanning.hpp
//! (Apache-2.0; see NOTICE). Changes: only the register tile, bf16 pages, the
//! shape of 16 query and two KV heads, and rows that read their whole history.

use splash_gguf::TensorType;
use splash_metal::{Buffer, CommandGraph, Device, PipelineKey, Size3, Storage};

use super::{GROUP_THREADS, LinearScratch, MAX_BLOCK_ROWS, MAX_LANES, dispatch, lane_bindings};
use crate::qwen4::kv::{KvStep, PAGE_TOKENS};
use crate::qwen4::weights::AttentionWeights;
use crate::{ModelError, Result};

/// The one shape compiled here.
const QUERY_HEADS: u32 = 16;
const KV_HEADS: u32 = 2;
const HEAD: u32 = 256;
/// Query heads that read a KV head.
const GROUP: u32 = QUERY_HEADS / KV_HEADS;
const HIDDEN_WIDTH: u32 = QUERY_HEADS * HEAD;
/// Columns of a packed row: queries and gate head by head, keys, values.
pub const ATTENTION_PACKED: u32 = 2 * HIDDEN_WIDTH + 2 * KV_HEADS * HEAD;

/// Rows of a tile, whose splits each read a part of its history.
const TILE_ROWS: u32 = 8;
/// Rows from one KV head's staged queries to the next one's: whole pages.
const CHUNK_STRIDE: u32 = MAX_BLOCK_ROWS.next_multiple_of(PAGE_TOKENS);
/// Tokens of a block, and blocks of a partition and of a split.
const BLOCK_TOKENS: u32 = 4;
const PARTITION_BLOCKS: u32 = 8;
const SPLIT_BLOCKS: u32 = 48;
const PAGES_PER_SPLIT: u32 = 16;
/// Splits the tiles of a lane share, and the most of them.
const SHARED_SPLITS: u32 = 32;
const MAX_SPLITS: u32 = 128;
/// Threadgroups a KV head's reduction takes.
const REDUCE_GROUPS: u32 = 64;

/// `SplashKvLayer`: where a layer is in the extent.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct KvLayer {
    pub extent_pages: u32,
    pub offset: u32,
}

/// `SplashAttentionSequence`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Sequence {
    committed_tokens: u32,
    row_bound: u32,
    layout_row: u32,
    stage_row: u32,
    chunk_stride: u32,
    page_table_entries: u32,
    split_count: u32,
    first_tile: u32,
    first_slot: u32,
    /// Zero: the rows read every block.
    block_stride: u32,
    block_list: u32,
}

/// `SplashAttentionParams`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Params {
    sequences: u32,
    first_sequence: u32,
    rows: u32,
    tiles: u32,
    trees: u32,
    last_rows: u32,
    kv: KvLayer,
    sequence: [Sequence; MAX_LANES],
}

const _: () = assert!(size_of::<Params>() == 32 + 44 * MAX_LANES);

/// Splits of each tile of a lane's `rows` rows after `committed` tokens, of
/// which a row reads `selected` blocks at most.
fn lane_splits(committed: u32, rows: u32, selected: u32) -> u32 {
    let tiles = rows.div_ceil(TILE_ROWS);
    if tiles > 1 {
        return (SHARED_SPLITS / tiles).max(1);
    }
    let visible = committed + rows;
    let by_pages = visible.div_ceil(PAGE_TOKENS).div_ceil(PAGES_PER_SPLIT);
    let blocks = visible.div_ceil(BLOCK_TOKENS).min(rows * (selected + 1));
    let by_blocks = blocks
        .div_ceil(SPLIT_BLOCKS)
        .max(blocks.div_ceil(PARTITION_BLOCKS).min(SHARED_SPLITS));
    by_pages
        .clamp(SHARED_SPLITS, MAX_SPLITS)
        .min(by_blocks.clamp(1, MAX_SPLITS))
}

/// How a step's rows are cut into tiles and splits.
struct Plan {
    params: Params,
    /// The most splits of a tile.
    splits: u32,
    /// Partials of all tiles: one a split and KV head.
    slots: u32,
}

impl Plan {
    fn new(step: &KvStep, layer: u32, selected: u32) -> Self {
        let mut sequence = [Sequence::default(); MAX_LANES];
        let (mut tiles, mut slots, mut splits) = (0, 0, 0);
        let lanes = step.lanes.iter().zip(step.block.lanes());
        for (i, (lane, rows)) in lanes.enumerate() {
            let of_tile = lane_splits(lane.committed, rows.rows, selected);
            sequence[i] = Sequence {
                committed_tokens: lane.committed,
                row_bound: rows.rows,
                stage_row: i as u32 * KV_HEADS * CHUNK_STRIDE,
                chunk_stride: CHUNK_STRIDE,
                page_table_entries: step.lane_pages,
                split_count: of_tile,
                first_tile: tiles,
                first_slot: slots,
                ..Sequence::default()
            };
            let of_lane = rows.rows.div_ceil(TILE_ROWS);
            tiles += of_lane;
            slots += of_lane * KV_HEADS * of_tile;
            splits = splits.max(of_tile);
        }
        Self {
            params: Params {
                sequences: step.lanes.len() as u32,
                first_sequence: 0,
                rows: step.block.rows(),
                tiles,
                trees: 1,
                last_rows: 0,
                kv: step.layout.kv_layer(layer),
                sequence,
            },
            splits,
            slots,
        }
    }
}

/// What the attention dispatches of one command graph share.
#[derive(Clone, Debug)]
pub struct AttentionScratch {
    /// Staged queries, `[lane][KV head][row][query head of its group]`.
    queries: Buffer,
    /// Each split's weighted values, and their scores' maximum and sum.
    partials: Buffer,
    statistics: Buffer,
    lanes: usize,
    slots: u32,
}

impl AttentionScratch {
    /// For steps of up to `lanes` lanes.
    pub fn new(device: &Device, lanes: usize) -> Result<Self> {
        // No dense history takes a lane past the splits its tiles share.
        let slots = lanes as u32 * KV_HEADS * SHARED_SPLITS;
        let slot_rows = (slots * TILE_ROWS * GROUP) as usize;
        let staged = lanes * (KV_HEADS * CHUNK_STRIDE * GROUP * HEAD) as usize;
        let private = |bytes: usize| device.buffer(bytes, Storage::Private);
        Ok(Self {
            queries: private(staged * 2)?,
            partials: private(slot_rows * HEAD as usize * size_of::<f32>())?,
            statistics: private(slot_rows * 2 * size_of::<f32>())?,
            lanes,
            slots,
        })
    }
}

fn page_tables(step: &KvStep) -> [Buffer; MAX_LANES] {
    let tables: Vec<Buffer> = step.lanes.iter().map(|l| l.pages.clone()).collect();
    lane_bindings(&tables)
}

/// Runs the `layer`-th attention layer over the step's rows: from bf16
/// `packed` rows of [`ATTENTION_PACKED`] columns, whose keys and values it
/// stores in the lanes' pages, to bf16 `hidden` rows, or in their place
/// `table` for the output projection's register tile. A row reads `selected`
/// blocks at most, which the step's histories must not exceed.
#[allow(clippy::too_many_arguments)]
pub fn attention_decode(
    graph: &mut CommandGraph,
    weights: &AttentionWeights,
    layer: u32,
    selected: u32,
    step: &KvStep,
    packed: &Buffer,
    hidden: &Buffer,
    table: Option<&LinearScratch>,
    scratch: &AttentionScratch,
) -> Result<()> {
    let plan = Plan::new(step, layer, selected);
    let rows = step.block.rows() as usize;
    let dense = step.lanes.iter().zip(step.block.lanes());
    let dense = dense.map(|(lane, rows)| lane.committed + rows.rows).max();
    let fits = weights.query_gate.rows == 2 * HIDDEN_WIDTH
        && weights.key.rows == KV_HEADS * HEAD
        && weights.value.rows == KV_HEADS * HEAD
        && [&weights.query_norm, &weights.key_norm].map(|n| n.dtype) == [TensorType::F32; 2]
        && layer < step.layout.layers
        && dense.is_some_and(|tokens| tokens <= selected * BLOCK_TOKENS)
        && step.lanes.len() <= scratch.lanes
        && plan.slots <= scratch.slots
        && packed.len() >= rows * ATTENTION_PACKED as usize * 2
        && hidden.len() >= rows * HIDDEN_WIDTH as usize * 2;
    if !fits {
        return Err(ModelError::Unsupported(format!("attention layer {layer}")));
    }
    graph.reach(&step.extent);
    let tables = page_tables(step);
    let lane_rows = &step.block.lane_rows;
    let AttentionScratch {
        queries,
        partials,
        statistics,
        ..
    } = scratch;

    let mut buffers = vec![
        packed.clone(),
        weights.query_norm.buffer.clone(),
        weights.key_norm.buffer.clone(),
        step.cosine.clone(),
        step.sine.clone(),
        queries.clone(),
    ];
    buffers.extend(tables.clone());
    buffers.push(lane_rows.clone());
    graph.push(dispatch(
        PipelineKey::new("attention_bf16_qkv_kv2_g8_vt_f32"),
        buffers,
        &plan.params,
        Size3::new(
            QUERY_HEADS + KV_HEADS,
            step.block.most_rows(),
            plan.params.sequences,
        ),
        GROUP_THREADS,
    ));

    // The partials stand in for the block lists, which no row has.
    let mut buffers = vec![queries.clone(), partials.clone(), statistics.clone()];
    buffers.extend(tables);
    buffers.extend([step.block.tree.clone(), lane_rows.clone()]);
    buffers.extend([partials, partials, partials].map(Buffer::clone));
    graph.push(dispatch(
        PipelineKey::new("attention_bf16_sparse_sgf_kv2_g8_vt"),
        buffers,
        &plan.params,
        Size3::new(KV_HEADS * plan.splits, plan.params.tiles, 1),
        GROUP_THREADS,
    ));

    let (to_table, [table, sums]) = match table {
        Some(scratch) => ("_table16f", scratch.table()),
        None => ("", [hidden, hidden]),
    };
    let buffers = [
        partials, statistics, packed, hidden, table, sums, lane_rows, partials,
    ];
    graph.push(dispatch(
        PipelineKey::new(format!("attention_sparse_reduce_kv2_g8_vt{to_table}")),
        buffers.map(Buffer::clone).to_vec(),
        &plan.params,
        Size3::new(KV_HEADS, REDUCE_GROUPS, plan.params.tiles),
        GROUP_THREADS,
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tile_splits_by_the_blocks_it_reads() {
        assert_eq!(lane_splits(0, 1, 512), 1);
        assert_eq!(lane_splits(31, 1, 512), 1);
        assert_eq!(lane_splits(32, 1, 512), 2);
        assert_eq!(lane_splits(75, 5, 512), 3);
        assert_eq!(lane_splits(1100, 8, 512), 32);
    }

    #[test]
    fn a_lanes_tiles_share_its_splits() {
        assert_eq!(lane_splits(0, 9, 512), 16);
        assert_eq!(lane_splits(2000, 16, 512), 16);
    }

    #[test]
    fn no_dense_history_outgrows_the_scratch() {
        for committed in 0..2048 {
            for rows in 1..=MAX_BLOCK_ROWS.min(2048 - committed) {
                let slots = rows.div_ceil(TILE_ROWS) * lane_splits(committed, rows, 512);
                assert!(slots <= SHARED_SPLITS, "{rows} rows after {committed}");
            }
        }
    }
}
