//! Greedy sampling.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/Sampling.cpp (Apache-2.0; see NOTICE). Changes: only argmax, without
//! constraint masks.

use splash_metal::{Buffer, CommandGraph, Device, PipelineKey, Size3, Storage};

use super::{GROUP_THREADS, dispatch};
use crate::{ModelError, Result};

/// The most lanes of one dispatch.
pub const MAX_LANES: usize = 8;
/// Parts of a logits row searched by a threadgroup each.
const SHARDS: u32 = 16;
const REDUCE_THREADS: u32 = 32;

/// The logits rows of one lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneRows {
    pub first: u32,
    pub rows: u32,
}

/// `TargetSamplingParams`; all zero but the vocabulary samples greedily.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SamplingParams {
    vocabulary: u32,
    mask_words: u32,
    mask_row: u32,
    top_k: [u32; MAX_LANES],
    temperature: [f32; MAX_LANES],
    top_p: [f32; MAX_LANES],
    min_p: [f32; MAX_LANES],
    sampling_mask: u32,
    constrained_mask: u32,
    exclude_stop_mask: u32,
    stop_tokens: [u32; 4],
    trees: u32,
}

const _: () = assert!(size_of::<SamplingParams>() == 172);

/// Every shard's best value and index.
#[derive(Clone, Debug)]
pub struct ArgmaxScratch {
    values: Buffer,
    indices: Buffer,
}

impl ArgmaxScratch {
    /// Scratch for logits rows below `rows`.
    pub fn new(device: &Device, rows: u32) -> Result<Self> {
        let shards = || device.buffer((rows * SHARDS) as usize * 4, Storage::Private);
        Ok(Self {
            values: shards()?,
            indices: shards()?,
        })
    }
}

/// The token of the highest f32 logit of every lane's rows, the lowest on a
/// tie, at the row's place in u32 `tokens`.
pub fn argmax(
    graph: &mut CommandGraph,
    device: &Device,
    logits: &Buffer,
    tokens: &Buffer,
    lanes: &[LaneRows],
    vocabulary: u32,
    scratch: &ArgmaxScratch,
) -> Result<()> {
    if lanes.is_empty() || lanes.len() > MAX_LANES {
        return Err(ModelError::Unsupported(format!(
            "{} sampling lanes",
            lanes.len()
        )));
    }
    let rows: Vec<u32> = lanes.iter().flat_map(|l| [l.first, l.rows]).collect();
    let lane_rows = device.buffer_with::<u32>(&rows)?;
    let most = lanes.iter().map(|l| l.rows).max().unwrap_or(0);
    let lanes = lanes.len() as u32;
    let params = SamplingParams {
        vocabulary,
        ..Default::default()
    };
    graph.push(dispatch(
        PipelineKey::new("decode_sample_argmax_sharded"),
        vec![
            logits.clone(),
            // The constraint masks, which no constrained lane reads.
            logits.clone(),
            scratch.values.clone(),
            scratch.indices.clone(),
            lane_rows.clone(),
        ],
        &params,
        Size3::new(most * SHARDS, lanes, 1),
        GROUP_THREADS,
    ));
    graph.push(dispatch(
        PipelineKey::new("decode_sample_argmax_reduce"),
        vec![
            scratch.values.clone(),
            scratch.indices.clone(),
            tokens.clone(),
            lane_rows,
        ],
        &params,
        Size3::new(most, lanes, 1),
        REDUCE_THREADS,
    ));
    Ok(())
}
