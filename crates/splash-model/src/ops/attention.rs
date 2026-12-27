//! The gated attention over a step's rows and the pages before them.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/PagedAttention.cpp and runtime/ops/AttentionPlanning.hpp
//! (Apache-2.0; see NOTICE). Changes: only the register tile, bf16 pages, the
//! shape of 16 query and two KV heads, and block lists only for prompts.

use splash_gguf::TensorType;
use splash_metal::{Buffer, CommandGraph, Device, PipelineKey, Size3, Storage};

use super::{
    GROUP_THREADS, LinearScratch, MAX_BLOCK_ROWS, MAX_LANES, SelectionScratch, block, dispatch,
    lane_bindings,
};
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
pub(super) const TILE_ROWS: u32 = 8;
/// Tokens of a block, and blocks of a partition and of a split.
const BLOCK_TOKENS: u32 = 4;
const PARTITION_BLOCKS: u32 = 8;
const SPLIT_BLOCKS: u32 = 48;
pub(super) const PAGES_PER_SPLIT: u32 = 16;
/// Splits the tiles of a lane share, and the most of them.
pub(super) const SHARED_SPLITS: u32 = 32;
pub(super) const MAX_SPLITS: u32 = 128;
/// Threads of a SIMD group.
const SIMD_WIDTH: u32 = 32;
/// Threadgroups a KV head's reduction takes.
const REDUCE_GROUPS: u32 = 64;

/// `SplashKvLayer`: where a layer is in an extent.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct KvLayer {
    pub extent_pages: u32,
    pub offset: u32,
}

/// `SplashAttentionSequence`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Sequence {
    pub committed_tokens: u32,
    pub row_bound: u32,
    pub layout_row: u32,
    pub stage_row: u32,
    pub chunk_stride: u32,
    pub page_table_entries: u32,
    pub split_count: u32,
    pub first_tile: u32,
    pub first_slot: u32,
    /// Zero: the rows read every block.
    pub block_stride: u32,
    pub block_list: u32,
}

/// `SplashAttentionParams`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct Params {
    pub sequences: u32,
    pub first_sequence: u32,
    pub rows: u32,
    pub tiles: u32,
    pub trees: u32,
    pub last_rows: u32,
    pub kv: KvLayer,
    pub sequence: [Sequence; MAX_LANES],
}

const _: () = assert!(size_of::<Params>() == 32 + 44 * MAX_LANES);

impl Params {
    /// The same for the slots the step's rows are stored in, one after another
    /// whatever row each follows.
    fn of_slots(mut self, step: &KvStep) -> Self {
        for (entry, of_rows) in self.sequence.iter_mut().zip(&step.block.sequences) {
            entry.committed_tokens = step.lanes[of_rows.lane].committed + of_rows.skipped;
        }
        self
    }
}

/// Splits of each tile of a sequence of `rows` rows after `committed` tokens, of
/// which a row reads `selected` blocks at most.
fn sequence_splits(committed: u32, rows: u32, selected: u32) -> u32 {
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

/// The most splits the tiles of a lane of up to `tokens` tokens have, unless
/// they are more tiles than that, with one each.
fn most_splits(tokens: u32, selected: u32) -> u32 {
    sequence_splits(tokens.saturating_sub(TILE_ROWS), TILE_ROWS, selected).max(SHARED_SPLITS)
}

/// The same of a row apart.
fn most_row_splits(tokens: u32, selected: u32) -> u32 {
    sequence_splits(tokens.saturating_sub(1), 1, selected)
}

/// Rows from one KV head's staged queries of a lane of `rows` rows to the next
/// one's: whole pages.
pub(super) fn chunk_stride(rows: u32) -> u32 {
    rows.next_multiple_of(PAGE_TOKENS)
}

/// How a step's rows are cut into tiles and splits.
struct Plan {
    params: Params,
    /// The most splits of a tile.
    splits: u32,
    /// Partials of all tiles: one a split and KV head.
    slots: u32,
    /// Rows of staged queries, of all KV heads.
    staged: u32,
}

impl Plan {
    fn new(step: &KvStep, layer: u32, selected: u32, lists: Option<&BlockLists>) -> Self {
        let mut sequence = [Sequence::default(); MAX_LANES];
        let (mut tiles, mut slots, mut splits, mut staged) = (0, 0, 0, 0);
        for (entry, of_rows) in sequence.iter_mut().zip(&step.block.sequences) {
            let committed = step.lanes[of_rows.lane].committed + of_rows.depth;
            let of_tile = sequence_splits(committed, of_rows.rows, selected);
            let stride = chunk_stride(of_rows.rows);
            *entry = Sequence {
                committed_tokens: committed,
                row_bound: of_rows.rows,
                stage_row: staged,
                chunk_stride: stride,
                page_table_entries: step.lane_pages,
                split_count: of_tile,
                first_tile: tiles,
                first_slot: slots,
                block_stride: lists.map_or(0, BlockLists::stride),
                block_list: tiles,
                ..Sequence::default()
            };
            let of_sequence = of_rows.rows.div_ceil(TILE_ROWS);
            staged += KV_HEADS * stride;
            tiles += of_sequence;
            slots += of_sequence * KV_HEADS * of_tile;
            splits = splits.max(of_tile);
        }
        Self {
            params: Params {
                sequences: step.block.sequences.len() as u32,
                first_sequence: 0,
                rows: step.block.rows(),
                tiles,
                trees: u32::from(step.block.by_tree),
                last_rows: 0,
                kv: step.layout.kv_layer(layer),
                sequence,
            },
            splits,
            slots,
            staged,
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
    slots: u32,
    staged: u32,
}

impl AttentionScratch {
    /// For steps of up to `lanes` lanes of up to `tokens` tokens, or of as many
    /// rows apart as they take, and prompts of up to `rows` rows, of which a row
    /// reads `selected` whole blocks at most.
    pub fn new(
        device: &Device,
        lanes: usize,
        rows: u32,
        tokens: u32,
        selected: u32,
    ) -> Result<Self> {
        let lanes = lanes as u32;
        let apart = MAX_LANES as u32;
        let splits = (lanes * most_splits(tokens, selected))
            .max(apart * most_row_splits(tokens, selected))
            .max(rows.div_ceil(TILE_ROWS));
        let slots = KV_HEADS * splits;
        let staged = (lanes * chunk_stride(MAX_BLOCK_ROWS))
            .max(apart * chunk_stride(1))
            .max(chunk_stride(rows));
        let staged = KV_HEADS * staged;
        let slot_rows = (slots * TILE_ROWS * GROUP) as usize;
        let queries = (staged * GROUP * HEAD) as usize;
        let private = |bytes: usize| device.buffer(bytes, Storage::Private);
        Ok(Self {
            queries: private(queries * 2)?,
            partials: private(slot_rows * HEAD as usize * size_of::<f32>())?,
            statistics: private(slot_rows * 2 * size_of::<f32>())?,
            slots,
            staged,
        })
    }
}

/// `SplashAttentionBlockListSequence`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct ListSequence {
    sequence: u32,
    row_bound: u32,
    first_position: u32,
    list: u32,
}

/// `SplashAttentionBlockListParams`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct ListParams {
    tile_rows: u32,
    mask_words: u32,
    stride: u32,
    sequences: u32,
    rows: u32,
    sequence: [ListSequence; MAX_LANES],
}

const _: () = assert!(size_of::<ListParams>() == 20 + 16 * MAX_LANES);

/// The blocks each tile attends, the sequences' tiles one after another.
#[derive(Clone, Debug)]
pub struct BlockLists {
    /// `[tile][stride]`: a block above eight bits, the tile's rows that
    /// attend it, in the blocks' order.
    pub entries: Buffer,
    /// Entries of each tile.
    pub counts: Buffer,
    tiles: u32,
    stride: u32,
}

impl BlockLists {
    /// For `tiles` tiles of rows that attend `top_blocks` blocks and their
    /// open one.
    pub fn new(device: &Device, top_blocks: u32, tiles: u32) -> Result<Self> {
        let stride = TILE_ROWS * (top_blocks + 1);
        let shared = |words: usize| device.buffer(words * size_of::<u32>(), Storage::Shared);
        Ok(Self {
            entries: shared(tiles as usize * stride as usize)?,
            counts: shared(tiles as usize)?,
            tiles,
            stride,
        })
    }

    /// Entries from one tile's to the next's.
    pub fn stride(&self) -> u32 {
        self.stride
    }
}

/// Lists the blocks each tile of the step's rows attends by their masks.
pub fn attention_block_lists(
    graph: &mut CommandGraph,
    step: &KvStep,
    selection: &SelectionScratch,
    lists: &BlockLists,
) -> Result<()> {
    selection.holds(step)?;
    let mut sequence = [ListSequence::default(); MAX_LANES];
    let mut tiles = 0;
    for ((index, entry), of_rows) in (0..).zip(&mut sequence).zip(&step.block.sequences) {
        *entry = ListSequence {
            sequence: index,
            row_bound: of_rows.rows,
            first_position: step.lanes[of_rows.lane].committed + of_rows.depth,
            list: tiles,
        };
        tiles += of_rows.rows.div_ceil(TILE_ROWS);
    }
    if tiles > lists.tiles {
        return Err(ModelError::Unsupported(format!(
            "block lists of {tiles} tiles"
        )));
    }
    let sequences = step.block.sequences.len() as u32;
    graph.push(dispatch(
        PipelineKey::new("attention_block_lists"),
        vec![
            selection.masks.clone(),
            lists.entries.clone(),
            lists.counts.clone(),
            step.block.sequence_rows.clone(),
        ],
        &ListParams {
            tile_rows: TILE_ROWS,
            mask_words: selection.mask_words(),
            stride: lists.stride,
            sequences,
            rows: step.block.rows(),
            sequence,
        },
        Size3::new(
            step.block.sequence_most_rows().div_ceil(TILE_ROWS),
            sequences,
            1,
        ),
        GROUP_THREADS,
    ));
    Ok(())
}

/// The pages of each sequence's lane.
fn page_tables(step: &KvStep) -> [Buffer; MAX_LANES] {
    let of_lane = |s: &block::Sequence| step.lanes[s.lane].pages.clone();
    let tables: Vec<Buffer> = step.block.sequences.iter().map(of_lane).collect();
    lane_bindings(&tables)
}

/// Runs the `layer`-th attention layer over the step's rows: from bf16
/// `packed` rows of [`ATTENTION_PACKED`] columns, whose keys and values it
/// stores in the lanes' pages, to bf16 `hidden` rows, or in their place
/// `table` for the output projection's register tile. A row reads `selected`
/// whole blocks at most and the open one: those `lists` has for its tile, by
/// the selection they were made of ([`attention_block_lists`]), or without
/// lists every one of its history, which must not hold more.
#[allow(clippy::too_many_arguments)]
pub fn attention_rows(
    graph: &mut CommandGraph,
    weights: &AttentionWeights,
    layer: u32,
    selected: u32,
    step: &KvStep,
    packed: &Buffer,
    hidden: &Buffer,
    table: Option<&LinearScratch>,
    lists: Option<(&BlockLists, &SelectionScratch)>,
    scratch: &AttentionScratch,
) -> Result<()> {
    let plan = Plan::new(step, layer, selected, lists.map(|l| l.0));
    let rows = step.block.rows() as usize;
    let readable = match lists {
        Some((lists, selection)) => {
            plan.params.tiles <= lists.tiles && selection.holds(step).is_ok()
        }
        None => step.most_tokens() / BLOCK_TOKENS <= selected,
    };
    let fits = weights.query_gate.rows == 2 * HIDDEN_WIDTH
        && weights.key.rows == KV_HEADS * HEAD
        && weights.value.rows == KV_HEADS * HEAD
        && [&weights.query_norm, &weights.key_norm].map(|n| n.dtype) == [TensorType::F32; 2]
        && layer < step.layout.layers
        && readable
        && plan.staged <= scratch.staged
        && plan.slots <= scratch.slots
        && packed.len() >= rows * ATTENTION_PACKED as usize * 2
        && hidden.len() >= rows * HIDDEN_WIDTH as usize * 2;
    if !fits {
        return Err(ModelError::Unsupported(format!("attention layer {layer}")));
    }
    step.reach_pages(graph);
    let tables = page_tables(step);
    let sequence_rows = &step.block.sequence_rows;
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
    buffers.push(sequence_rows.clone());
    graph.push(dispatch(
        PipelineKey::new("attention_bf16_qkv_kv2_g8_vt_f32"),
        buffers,
        &plan.params.of_slots(step),
        Size3::new(
            QUERY_HEADS + KV_HEADS,
            step.block.sequence_most_rows(),
            plan.params.sequences,
        ),
        GROUP_THREADS,
    ));

    // The partials stand in for lists a step does not have. Only decode rows
    // read their masks beside their lists.
    let [entries, counts, row_masks] = match lists {
        Some((lists, selection)) => [&lists.entries, &lists.counts, &selection.row_masks],
        None => [partials; 3],
    };
    let mut buffers = vec![queries.clone(), partials.clone(), statistics.clone()];
    buffers.extend(tables);
    buffers.extend([step.block.tree.clone(), sequence_rows.clone()]);
    buffers.extend([entries, counts, row_masks].map(Buffer::clone));
    let (split, threads) = split_tile(step.block.by_tree, step.block.sequence_most_rows());
    graph.push(dispatch(
        PipelineKey::new(split),
        buffers,
        &plan.params,
        Size3::new(KV_HEADS * plan.splits, plan.params.tiles, 1),
        threads,
    ));

    let (to_table, [table, sums]) = match table {
        Some(scratch) => ("_table16f", scratch.table()),
        None => ("", [hidden, hidden]),
    };
    let buffers = [
        partials,
        statistics,
        packed,
        hidden,
        table,
        sums,
        sequence_rows,
        counts,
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

/// `SplashKvPathCommitParams`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct PathCommitParams {
    pub extent_pages: u32,
    pub layers: u32,
    pub committed_tokens: [u32; MAX_LANES],
}

/// Moves every layer's keys and values of each lane's accepted path (a u32 mask
/// of its rows) to the slots of their positions.
pub fn attention_commit(graph: &mut CommandGraph, step: &KvStep, paths: &Buffer) {
    let mut committed_tokens = [0; MAX_LANES];
    for (tokens, lane) in committed_tokens.iter_mut().zip(&step.lanes) {
        *tokens = lane.committed;
    }
    let tables: Vec<Buffer> = step.lanes.iter().map(|l| l.pages.clone()).collect();
    let mut buffers = lane_bindings(&tables).to_vec();
    buffers.push(paths.clone());
    step.reach_pages(graph);
    graph.push(dispatch(
        PipelineKey::new("attention_bf16_commit_kv2_vt"),
        buffers,
        &PathCommitParams {
            extent_pages: step.layout.extent_pages,
            layers: step.layout.layers,
            committed_tokens,
        },
        Size3::new(KV_HEADS * step.layout.layers, step.lanes.len() as u32, 1),
        GROUP_THREADS,
    ));
}

/// The pipeline of a tile's split, and the threads of its threadgroups. A tile
/// gives each of its rows a SIMD group; of a row apart, one is enough.
fn split_tile(by_tree: bool, most_rows: u32) -> (&'static str, u32) {
    if !by_tree && most_rows == 1 {
        ("attention_bf16_sparse_row_kv2_g8_vt", SIMD_WIDTH)
    } else {
        ("attention_bf16_sparse_sgf_kv2_g8_vt", GROUP_THREADS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::dimensions::QWEN4_35B;

    #[test]
    fn a_split_of_a_row_apart_is_one_simd_group() {
        let row = ("attention_bf16_sparse_row_kv2_g8_vt", 32);
        let tile = ("attention_bf16_sparse_sgf_kv2_g8_vt", 256);
        assert_eq!(split_tile(false, 1), row);
        assert_eq!(split_tile(false, 2), tile);
        assert_eq!(split_tile(true, 1), tile);
    }

    #[test]
    fn a_tile_splits_by_the_blocks_it_reads() {
        assert_eq!(sequence_splits(0, 1, 512), 1);
        assert_eq!(sequence_splits(31, 1, 512), 1);
        assert_eq!(sequence_splits(32, 1, 512), 2);
        assert_eq!(sequence_splits(75, 5, 512), 3);
        assert_eq!(sequence_splits(1100, 8, 512), 32);
    }

    #[test]
    fn a_lanes_tiles_share_its_splits() {
        assert_eq!(sequence_splits(0, 9, 512), 16);
        assert_eq!(sequence_splits(2000, 16, 512), 16);
    }

    #[test]
    fn a_sparse_tile_splits_by_the_blocks_it_may_select() {
        assert_eq!(sequence_splits(4000, 1, 512), 32);
        assert_eq!(sequence_splits(100_000, 8, 512), 86);
        assert_eq!(sequence_splits(1_048_568, 8, 512), 86);
    }

    #[test]
    fn no_history_outgrows_its_capacitys_splits() {
        for tokens in [1, 2051, 2052, 16_000, 32_768, 131_072, 1_048_576] {
            let most = most_splits(tokens, 512);
            for rows in 1..=TILE_ROWS.min(tokens) {
                for committed in (0..=tokens - rows).step_by(61).chain([tokens - rows]) {
                    assert!(
                        sequence_splits(committed, rows, 512) <= most,
                        "{rows} after {committed}"
                    );
                }
            }
        }
    }

    #[test]
    fn no_dense_history_outgrows_the_scratch() {
        let most = QWEN4_35B.dense_tokens();
        assert_eq!(most, 2051, "the tail block is always read");
        for committed in 0..most {
            for rows in 1..=MAX_BLOCK_ROWS.min(most - committed) {
                let slots = rows.div_ceil(TILE_ROWS) * sequence_splits(committed, rows, 512);
                assert!(slots <= SHARED_SPLITS, "{rows} rows after {committed}");
            }
            let rows = most - committed;
            let tiles = rows.div_ceil(TILE_ROWS);
            let slots = tiles * sequence_splits(committed, rows, 512);
            assert!(slots <= tiles.max(SHARED_SPLITS), "a prompt of {rows} rows");
        }
    }
}
