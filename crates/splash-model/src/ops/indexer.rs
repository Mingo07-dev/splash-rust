//! The block indexer's keys, one for every four tokens, which the sparse
//! attention selects blocks by.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/BlockIndexer.cpp (`addTreePool`, `addCommit`, `addPool` and
//! `addPending`; Apache-2.0; see NOTICE). Changes: no selection, as no
//! history is long enough for one yet.

use splash_metal::{Buffer, CommandGraph, PipelineKey, Size3};

use super::{MAX_LANES, dispatch, lane_bindings};
use crate::qwen4::kv::KvStep;
use crate::qwen4::weights::AttentionWeights;
use crate::{ModelError, Result};

/// Dimensions of a key, a thread each.
const KEY_THREADS: u32 = 128;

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
