//! The block indexer's keys, one for every four tokens, which the sparse
//! attention selects blocks by.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/BlockIndexer.cpp (`addProject`, `addTreePool`, `addCommit`,
//! `addPool`, `addPending` and `addSelect`; Apache-2.0; see NOTICE). Changes:
//! only a prompt's rows select.

use splash_metal::{Buffer, CommandGraph, Device, PipelineKey, Size3, Storage};

use super::{GROUP_THREADS, MAX_LANES, dispatch, lane_bindings};
use crate::qwen4::kv::KvStep;
use crate::qwen4::weights::{AttentionWeights, Floats};
use crate::{ModelError, Result};

/// Dimensions of a key, a thread each.
const KEY_THREADS: u32 = 128;
const DIMENSION: u32 = 128;
/// Query heads of a row, which has one key head.
const HEADS: u32 = 4;
const BLOCK_TOKENS: u32 = 4;
/// Rows and blocks of a tile of scores.
const SCORE_ROWS: u32 = 8;
const SCORE_BLOCKS: u32 = 32;
const SELECT_THREADS: u32 = 1024;
/// Rows of a tile of the attention, and how many blocks past a row's open one
/// the tile's list reads its mask.
const TILE_ROWS: u32 = 8;
const TILE_SLACK: u32 = (TILE_ROWS - 1).div_ceil(BLOCK_TOKENS);
const WORD_BITS: u32 = u32::BITS;
/// Tokens of the model's whole window, and the rows of a prompt whose scores
/// over it the score scratch holds.
const WINDOW_TOKENS: u32 = 1 << 20;
const WINDOW_SCORE_ROWS: u32 = 256;

/// Words of a row's mask in a lane of up to `tokens` tokens.
const fn mask_words(tokens: u32) -> u32 {
    // The last tile may pass the last token.
    let open = (tokens + 2 * TILE_ROWS - 1) / BLOCK_TOKENS;
    (open + 1 + TILE_SLACK).div_ceil(WORD_BITS)
}

/// Rows of a prompt to score at a time in a lane of up to `tokens` tokens:
/// whole tiles whose scores take no more than the window's.
pub fn prompt_score_rows(tokens: u32) -> u32 {
    let rows = WINDOW_SCORE_ROWS * mask_words(WINDOW_TOKENS) / mask_words(tokens);
    (rows / SCORE_ROWS).max(1) * SCORE_ROWS
}

/// `BlockIndexerProjectParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ProjectParams {
    sequences: u32,
    rows: u32,
}

/// `BlockIndexerTreeParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct TreeParams {
    lanes: u32,
    first_position: [u32; MAX_LANES],
    counts: [u32; MAX_LANES],
    lane_records: u32,
    /// The selection's, which the pool does not read, down to `index_offset`.
    top_blocks: u32,
    mask_words: u32,
    score_stride: u32,
    index_offset: u32,
    rope_scale: f32,
    select_shards: u32,
}

const _: () = assert!(size_of::<TreeParams>() == 32 + 8 * MAX_LANES);

/// `BlockIndexerCommitParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct CommitParams {
    lanes: u32,
    layer_rows: u32,
    index_layer_bytes: u32,
    fold_rows: u32,
    first_position: [u32; MAX_LANES],
}

const _: () = assert!(size_of::<CommitParams>() == 16 + 4 * MAX_LANES);

/// `BlockIndexerSequenceParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct SequenceParams {
    first_position: u32,
    rows: u32,
    blocks: u32,
    row_offset: u32,
    /// The selection's, which the pool does not read, down to `index_offset`.
    top_blocks: u32,
    mask_words: u32,
    score_stride: u32,
    index_offset: u32,
    rope_scale: f32,
}

const _: () = assert!(size_of::<SequenceParams>() == 36);

/// `BlockIndexerPendingParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct PendingParams {
    first_position: u32,
    retained: u32,
}

/// Where rows select the blocks they attend.
#[derive(Clone, Debug)]
pub struct SelectionScratch {
    /// The rows' queries, bf16 `[row][head][dimension]`.
    pub queries: Buffer,
    /// fp32 `[row][block]`, of the rows scored in one turn.
    pub scores: Buffer,
    /// A bit for each block a row attends, `[row][word]`; of the words past a
    /// tile's history anything.
    pub masks: Buffer,
    rows: u32,
    score_rows: u32,
    mask_words: u32,
}

impl SelectionScratch {
    /// For `rows` rows of lanes of up to `tokens` tokens, `score_rows` of them
    /// scored at a time.
    pub fn new(device: &Device, tokens: u32, rows: u32, score_rows: u32) -> Result<Self> {
        if tokens == 0 || rows == 0 || score_rows == 0 {
            return Err(ModelError::Unsupported(format!(
                "a selection of {rows} rows of {tokens} tokens, {score_rows} at a time"
            )));
        }
        let mask_words = mask_words(tokens);
        let score_rows = score_rows.min(rows);
        let shared =
            |rows: u32, bytes: u32| device.buffer(rows as usize * bytes as usize, Storage::Shared);
        Ok(Self {
            queries: shared(rows, HEADS * DIMENSION * 2)?,
            scores: shared(score_rows, mask_words * WORD_BITS * 4)?,
            masks: shared(rows, mask_words * 4)?,
            rows,
            score_rows,
            mask_words,
        })
    }

    pub fn mask_words(&self) -> u32 {
        self.mask_words
    }

    /// Whether the rows of a step fit, and the blocks of their histories.
    pub(super) fn holds(&self, step: &KvStep) -> Result<()> {
        let rows = step.block.rows();
        let blocks = step.most_tokens() / BLOCK_TOKENS;
        if rows > self.rows || blocks + TILE_SLACK >= self.mask_words * WORD_BITS {
            return Err(ModelError::Unsupported(format!(
                "a selection of {rows} rows over {blocks} blocks"
            )));
        }
        Ok(())
    }
}

/// Normalizes and rotates the rows' projected fp32 `query`, `[row][head][128]`,
/// into the selection's queries, and keeps `key`, `[row][128]`, as the
/// layer's raw keys. Reads the step's rotary tables.
pub fn indexer_project(
    graph: &mut CommandGraph,
    query_norm: &Floats,
    layer: u32,
    query: &Buffer,
    key: &Buffer,
    step: &KvStep,
    selection: &SelectionScratch,
) -> Result<()> {
    selection.holds(step)?;
    let lanes = step.lanes.len() as u32;
    let raw_keys = step.layer_keys(&step.raw_keys, layer)?;
    let buffers = [
        query,
        key,
        &query_norm.buffer,
        &step.cosine,
        &step.sine,
        &selection.queries,
        &raw_keys,
        &step.block.lane_rows,
    ];
    graph.push(dispatch(
        PipelineKey::new("block_indexer_project"),
        buffers.map(Buffer::clone).to_vec(),
        &ProjectParams {
            sequences: lanes,
            rows: step.block.rows(),
        },
        // A group for each query head and one for the key.
        Size3::new(step.block.most_rows(), HEADS + 1, lanes),
        KEY_THREADS,
    ));
    Ok(())
}

/// Masks the blocks each row of a prompt attends: the `top_blocks` its queries
/// score highest in the layer's index, all if it has no more, and its open
/// one. The index must hold the blocks the rows end ([`indexer_prompt`]).
pub fn indexer_select(
    graph: &mut CommandGraph,
    layer: u32,
    top_blocks: u32,
    step: &KvStep,
    selection: &SelectionScratch,
) -> Result<()> {
    let [lane] = step.lanes.as_slice() else {
        return Err(ModelError::Unsupported("a prompt of many lanes".into()));
    };
    if layer >= step.layout.layers {
        return Err(ModelError::Unsupported(format!("attention layer {layer}")));
    }
    selection.holds(step)?;
    let (first_position, rows) = (lane.committed, step.block.rows());
    let blocks = (first_position + rows) / BLOCK_TOKENS;
    graph.reach(&step.extent);
    for row_offset in (0..rows).step_by(selection.score_rows as usize) {
        let params = SequenceParams {
            first_position,
            rows: selection.score_rows.min(rows - row_offset),
            blocks,
            row_offset,
            top_blocks,
            mask_words: selection.mask_words,
            score_stride: selection.mask_words * WORD_BITS,
            index_offset: layer * step.layout.index_layer_bytes() as u32,
            rope_scale: 1.0,
        };
        // No row has more blocks than it takes.
        if blocks > top_blocks {
            graph.push(dispatch(
                PipelineKey::new("block_indexer_score_sgf"),
                vec![
                    selection.queries.clone(),
                    lane.index_pages.clone(),
                    selection.scores.clone(),
                ],
                &params,
                Size3::new(
                    blocks.div_ceil(SCORE_BLOCKS),
                    params.rows.div_ceil(SCORE_ROWS),
                    1,
                ),
                GROUP_THREADS,
            ));
        }
        graph.push(dispatch(
            PipelineKey::new("block_indexer_select"),
            vec![selection.scores.clone(), selection.masks.clone()],
            &params,
            Size3::linear(params.rows),
            SELECT_THREADS,
        ));
    }
    Ok(())
}

fn first_positions(step: &KvStep) -> [u32; MAX_LANES] {
    let mut positions = [0; MAX_LANES];
    for (position, lane) in positions.iter_mut().zip(&step.lanes) {
        *position = lane.committed;
    }
    positions
}

/// The key of each block a row of the step ends, from the raw keys of the
/// step's rows and of the open block before them.
pub fn indexer_pool(
    graph: &mut CommandGraph,
    weights: &AttentionWeights,
    layer: u32,
    step: &KvStep,
) -> Result<()> {
    let pending_bytes = step.layout.pending_bytes;
    let pending = step.lanes.iter().map(|lane| {
        lane.pending
            .view(layer as usize * pending_bytes, pending_bytes)
    });
    let pending: Vec<Buffer> = pending.collect::<std::result::Result<_, _>>()?;
    let mut buffers = vec![
        step.blocks.clone(),
        step.layer_keys(&step.raw_keys, layer)?,
        step.block.tree.clone(),
        step.block.lane_rows.clone(),
    ];
    buffers.extend(lane_bindings(&pending));
    buffers.extend([
        weights.indexer_key_norm.buffer.clone(),
        step.inverse_frequencies.clone(),
        step.layer_keys(&step.block_keys, layer)?,
    ]);
    let lanes = step.lanes.len() as u32;
    graph.push(dispatch(
        PipelineKey::new("block_indexer_pool_tree_precise"),
        buffers,
        &TreeParams {
            lanes,
            first_position: first_positions(step),
            counts: [KvStep::LANE_BLOCKS; MAX_LANES],
            lane_records: KvStep::LANE_BLOCKS,
            top_blocks: 0,
            mask_words: 0,
            score_stride: 0,
            index_offset: 0,
            rope_scale: 1.0,
            select_shards: 1,
        },
        Size3::new(step.block.most_rows(), lanes, 1),
        KEY_THREADS,
    ));
    Ok(())
}

/// Puts the key of each block a prompt's rows end in the layer's index, and the
/// raw keys of the rows after the last one in its next open block.
pub fn indexer_prompt(
    graph: &mut CommandGraph,
    weights: &AttentionWeights,
    layer: u32,
    step: &KvStep,
) -> Result<()> {
    let [lane] = step.lanes.as_slice() else {
        return Err(ModelError::Unsupported("a prompt of many lanes".into()));
    };
    let (first_position, rows) = (lane.committed, step.block.rows());
    let layout = &step.layout;
    let raw_keys = step.layer_keys(&step.raw_keys, layer)?;
    let of_layer = |pending: &Buffer| {
        let bytes = layout.pending_bytes;
        pending.view(layer as usize * bytes, bytes)
    };
    let (pending, next_pending) = (of_layer(&lane.pending)?, of_layer(&lane.next_pending)?);
    let ended = |tokens: u32| tokens / layout.block_tokens;
    let blocks = ended(first_position + rows) - ended(first_position);
    if blocks > 0 {
        graph.reach(&step.extent);
        let buffers = [
            &step.blocks,
            &raw_keys,
            &pending,
            &weights.indexer_key_norm.buffer,
            &step.inverse_frequencies,
            &lane.index_pages,
        ];
        graph.push(dispatch(
            PipelineKey::new("block_indexer_pool_precise"),
            buffers.map(Buffer::clone).to_vec(),
            &SequenceParams {
                first_position,
                rows,
                blocks,
                row_offset: 0,
                top_blocks: 0,
                mask_words: 0,
                score_stride: 0,
                index_offset: layer * layout.index_layer_bytes() as u32,
                rope_scale: 1.0,
            },
            Size3::linear(blocks),
            KEY_THREADS,
        ));
    }
    graph.push(dispatch(
        PipelineKey::new("block_indexer_pending"),
        vec![raw_keys, pending, next_pending],
        &PendingParams {
            first_position,
            retained: rows,
        },
        Size3::linear(1),
        KEY_THREADS,
    ));
    Ok(())
}

/// Moves what each lane's accepted path (a u32 mask of its rows) completed
/// into every layer's index, and the rest into its open block.
pub fn indexer_commit(graph: &mut CommandGraph, step: &KvStep, paths: &Buffer) {
    let of_lanes = |buffer: fn(&crate::qwen4::kv::KvLaneStep) -> &Buffer| {
        let buffers: Vec<Buffer> = step.lanes.iter().map(|l| buffer(l).clone()).collect();
        lane_bindings(&buffers)
    };
    let mut buffers = vec![
        step.raw_keys.clone(),
        step.block_keys.clone(),
        paths.clone(),
        step.block.lane_rows.clone(),
    ];
    buffers.extend(of_lanes(|l| &l.pending));
    buffers.extend(of_lanes(|l| &l.next_pending));
    buffers.extend(of_lanes(|l| &l.index_pages));
    let lanes = step.lanes.len() as u32;
    graph.reach(&step.extent);
    graph.push(dispatch(
        PipelineKey::new("block_indexer_commit"),
        buffers,
        &CommitParams {
            lanes,
            layer_rows: step.layer_rows,
            index_layer_bytes: step.layout.index_layer_bytes() as u32,
            fold_rows: 0,
            first_position: first_positions(step),
        },
        Size3::new(step.layout.layers, lanes, 1),
        KEY_THREADS,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_prompts_scores_take_no_more_than_the_windows() {
        assert_eq!(prompt_score_rows(WINDOW_TOKENS), 256);
        assert_eq!(prompt_score_rows(2 * WINDOW_TOKENS), 128);
        for tokens in [1, 2052, 8192, 131_072, 232_448] {
            let rows = prompt_score_rows(tokens);
            assert!(rows >= 256 && rows.is_multiple_of(SCORE_ROWS));
            assert!(rows * mask_words(tokens) <= 256 * mask_words(WINDOW_TOKENS));
        }
    }
}
