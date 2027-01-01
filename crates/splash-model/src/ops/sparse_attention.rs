//! NemoChonk's attention: sixteen heads of queries over one of keys and
//! values, past `selected_keys` tokens only over those its indexer scores
//! best for a row.
//!
//! Translated in part from iansltx/splash (bb82b06f),
//! runtime/ops/ResidentOps.cpp (`addDsa…`) and with the parameters of
//! runtime/metal/abi/NemoChonk.h (Apache-2.0; see NOTICE). Changes: no page
//! table; a decode row's keys are gathered in two passes, in a fixed order.

use splash_metal::{Buffer, CommandGraph, Device, PipelineKey, Size3, Storage};

use super::{GROUP_THREADS, dispatch};
use crate::nemochonk::Dimensions;
use crate::nemochonk::kv::{KvLayer, KvStep};
use crate::nemochonk::weights::{LayerNorm, SparseAttentionWeights, outputs};
use crate::{ModelError, Result};

/// Rows whose scores are in memory together.
const SCORE_ROWS: u32 = 64;
/// The most rows that are scored one by one, each to the bits it has alone.
const SINGLE_SCORES: u32 = 8;
/// The most rows that attend in parts, each to the bits it has alone.
const SPLIT_ROWS: u32 = 31;
const MOST_SPLITS: u32 = 32;
const SPLIT_KEYS: u32 = 16;
const TILE_THREADS: u32 = 128;
const SPLIT_THREADS: u32 = 512;
/// The most threadgroups that select one row's keys, and the keys of each.
const SELECT_GROUPS: u32 = 64;
const SELECT_KEYS: u32 = 1024;
/// Passes of the selection's radix histogram.
const SELECT_PASSES: u32 = 3;
/// A histogram of 2,048 bins, 4 values of state, and two counts a group.
const SELECT_STATE: u32 = 2048 + 4 + 2 * SELECT_GROUPS;

/// `NemoDsaWriteParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct StoreParams {
    rows: u32,
    first: u32,
    packed: u32,
    head: u32,
    index: u32,
    epsilon: f32,
}

/// `NemoNormParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct NormParams {
    rows: u32,
    width: u32,
    epsilon: f32,
}

/// `NemoDsaIndexerParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct IndexerParams {
    rows: u32,
    first: u32,
    tokens: u32,
    selected: u32,
    heads: u32,
    head: u32,
    score_stride: u32,
    weight_stride: u32,
    scale: f32,
}

/// `NemoDsaTopkPassParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct PassParams {
    position: u32,
    selected: u32,
    groups: u32,
    pass: u32,
}

/// `NemoDsaMqaParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct AttentionParams {
    rows: u32,
    first: u32,
    tokens: u32,
    selected: u32,
    heads: u32,
    head: u32,
    packed: u32,
    splits: u32,
    scale: f32,
}

/// What lies between the dispatches of the attention.
#[derive(Clone, Debug)]
pub struct SparseScratch {
    rows: u32,
    /// Tokens a row's scores have room for.
    tokens: u32,
    scores: Buffer,
    /// Its histogram is zero between dispatches.
    state: Buffer,
    /// The positions of each row's keys.
    pub selected: Buffer,
    partials: [Buffer; 3],
}

impl SparseScratch {
    /// Scratch for steps of up to `rows` rows and sequences of up to `tokens`
    /// tokens.
    pub fn new(device: &Device, dims: &Dimensions, rows: u32, tokens: u32) -> Result<Self> {
        let words = |counts: &[u32], storage| {
            let count: usize = counts.iter().map(|&c| c as usize).product();
            device.buffer((count * size_of::<u32>()).max(16), storage)
        };
        // Whole vectors of scores.
        let tokens = tokens.next_multiple_of(4);
        let parts = [rows.min(SPLIT_ROWS), MOST_SPLITS, dims.query_heads];
        let part = |width: u32| words(&[parts[0], parts[1], parts[2], width], Storage::Private);
        Ok(Self {
            rows,
            tokens,
            scores: words(&[rows.min(SCORE_ROWS), tokens], Storage::Private)?,
            state: words(&[SELECT_STATE], Storage::Shared)?,
            selected: words(&[rows, dims.selected_keys], Storage::Shared)?,
            partials: [part(1)?, part(1)?, part(dims.head)?],
        })
    }

    fn check(&self, step: &KvStep) -> Result<()> {
        if step.rows == 0 || step.rows > self.rows || step.tokens() > self.tokens {
            return Err(ModelError::Unsupported(format!(
                "an attention step of {} rows to {} tokens",
                step.rows,
                step.tokens()
            )));
        }
        Ok(())
    }
}

/// Whether some row of the step sees more tokens than it attends to.
pub fn selects(dims: &Dimensions, step: &KvStep) -> bool {
    step.tokens() > dims.selected_keys
}

/// Stores the step's keys, values (of its bf16 `packed` rows) and indexer keys
/// in layer `layer`'s slots.
pub fn store_keys(
    graph: &mut CommandGraph,
    dims: &Dimensions,
    weights: &SparseAttentionWeights,
    (step, layer): (&KvStep, usize),
    [packed, index]: [&Buffer; 2],
) {
    let norm = &weights.indexer_key_norm;
    let slots = &step.layers[layer];
    let buffers = [
        packed,
        index,
        &norm.weight.buffer,
        &norm.bias.buffer,
        &slots.keys,
        &slots.key_scales,
        &slots.values,
        &slots.value_scales,
        &slots.index,
        &slots.index_scales,
    ];
    graph.push(dispatch(
        PipelineKey::new("nemo_dsa_write_cache"),
        buffers.map(Buffer::clone).to_vec(),
        &StoreParams {
            rows: step.rows,
            first: step.first,
            packed: outputs(&weights.qkv),
            head: dims.head,
            index: dims.indexer_head,
            epsilon: dims.layer_norm_epsilon,
        },
        Size3::linear(step.rows),
        TILE_THREADS,
    ));
}

/// Normalizes `rows` bf16 rows by their mean and variance.
pub fn layer_norm_rows(
    graph: &mut CommandGraph,
    norm: &LayerNorm,
    epsilon: f32,
    [input, output]: [&Buffer; 2],
    rows: u32,
) {
    let buffers = [input, &norm.weight.buffer, &norm.bias.buffer, output];
    graph.push(dispatch(
        PipelineKey::new("nemo_layernorm_bf16"),
        buffers.map(Buffer::clone).to_vec(),
        &NormParams {
            rows,
            width: norm.weight.columns,
            epsilon,
        },
        Size3::linear(rows),
        GROUP_THREADS,
    ));
}

/// Selects the keys of the step's rows that see more than they attend to, from
/// the indexer's bf16 `queries` and the fp32 `weights` of its heads, eight a
/// row.
pub fn select_keys(
    graph: &mut CommandGraph,
    dims: &Dimensions,
    (step, layer): (&KvStep, usize),
    [queries, weights]: [&Buffer; 2],
    scratch: &SparseScratch,
) -> Result<()> {
    const WEIGHTS: u32 = 8;
    scratch.check(step)?;
    let slots = &step.layers[layer];
    let mut done = 0;
    while done < step.rows {
        let params = IndexerParams {
            rows: (step.rows - done).min(SCORE_ROWS),
            first: step.first + done,
            tokens: step.tokens(),
            selected: dims.selected_keys,
            heads: dims.indexer_heads,
            head: dims.indexer_head,
            score_stride: scratch.tokens,
            weight_stride: WEIGHTS,
            scale: (dims.indexer_width() as f32).sqrt().recip(),
        };
        let rows_of = |buffer: &Buffer, width: u32| {
            let width = width as usize;
            buffer.view(done as usize * width, params.rows as usize * width)
        };
        let queries = rows_of(queries, dims.indexer_width() * 2)?;
        let weights = rows_of(weights, WEIGHTS * 4)?;
        let selected = rows_of(&scratch.selected, dims.selected_keys * 4)?;
        score(
            graph,
            slots,
            &params,
            step.rows,
            [queries, weights],
            scratch,
        );
        if step.rows == 1 {
            select_one(graph, dims, step.first, &selected, scratch);
        } else {
            graph.push(dispatch(
                PipelineKey::new("nemo_dsa_indexer_topk"),
                vec![scratch.scores.clone(), selected],
                &params,
                Size3::linear(params.rows),
                GROUP_THREADS,
            ));
        }
        done += params.rows;
    }
    Ok(())
}

/// Scores all tokens for some rows of a step of `step_rows`.
fn score(
    graph: &mut CommandGraph,
    slots: &KvLayer,
    params: &IndexerParams,
    step_rows: u32,
    [queries, weights]: [Buffer; 2],
    scratch: &SparseScratch,
) {
    let (kernel, groups) = if step_rows <= SINGLE_SCORES {
        (
            "nemo_dsa_indexer_scores",
            [params.tokens.div_ceil(TILE_THREADS), params.rows],
        )
    } else {
        (
            "nemo_dsa_indexer_scores_prefill",
            [params.tokens.div_ceil(32), params.rows.div_ceil(16)],
        )
    };
    let buffers = vec![
        queries,
        slots.index.clone(),
        slots.index_scales.clone(),
        weights,
        scratch.scores.clone(),
    ];
    let groups = Size3::new(groups[0], groups[1], 1);
    graph.push(dispatch(
        PipelineKey::new(kernel),
        buffers,
        params,
        groups,
        TILE_THREADS,
    ));
}

/// Selects the keys of the row at `position` on more than one threadgroup, in
/// the order that `nemo_dsa_indexer_topk` gives them.
fn select_one(
    graph: &mut CommandGraph,
    dims: &Dimensions,
    position: u32,
    selected: &Buffer,
    scratch: &SparseScratch,
) {
    let groups = (position + 1).div_ceil(SELECT_KEYS).min(SELECT_GROUPS);
    let mut push = |kernel: &str, buffers: &[&Buffer], groups_of, pass| {
        let params = PassParams {
            position,
            selected: dims.selected_keys,
            groups,
            pass,
        };
        graph.push(dispatch(
            PipelineKey::new(format!("nemo_dsa_topk_decode_{kernel}")),
            buffers.iter().map(|&b| b.clone()).collect(),
            &params,
            Size3::linear(groups_of),
            GROUP_THREADS,
        ));
    };
    let SparseScratch { scores, state, .. } = scratch;
    for pass in 0..SELECT_PASSES {
        push("hist", &[scores, state], groups, pass);
        push("step", &[state], 1, pass);
    }
    push("count", &[scores, state], groups, 0);
    push("gather", &[scores, state, selected], groups, 0);
}

/// Attends with the queries of the step's `packed` rows to the keys of layer
/// `layer`: all up to a row's own, or those selected for it. Writes the heads'
/// bf16 rows.
pub fn attend_keys(
    graph: &mut CommandGraph,
    dims: &Dimensions,
    (step, layer): (&KvStep, usize),
    [packed, output]: [&Buffer; 2],
    scratch: &SparseScratch,
) -> Result<()> {
    scratch.check(step)?;
    let split = step.rows <= SPLIT_ROWS;
    let keys = step.tokens().min(dims.selected_keys);
    let splits = if split {
        keys.div_ceil(SPLIT_KEYS).min(MOST_SPLITS)
    } else {
        1
    };
    let params = AttentionParams {
        rows: step.rows,
        first: step.first,
        tokens: step.tokens(),
        selected: dims.selected_keys,
        heads: dims.query_heads,
        head: dims.head,
        packed: dims.attention_width() + 2 * dims.head,
        splits,
        scale: (dims.head as f32).sqrt().recip(),
    };
    let slots = &step.layers[layer];
    let mut push = |kernel: &str, after: &[&Buffer], groups, threads| {
        let read = [
            packed,
            &slots.keys,
            &slots.key_scales,
            &slots.values,
            &slots.value_scales,
            &scratch.selected,
        ];
        let buffers = read.iter().chain(after).map(|&b| b.clone()).collect();
        let pipeline = PipelineKey::new(format!("nemo_dsa_mqa_{kernel}"));
        graph.push(dispatch(pipeline, buffers, &params, groups, threads));
    };
    if !split {
        push(
            "prefill",
            &[output],
            Size3::new(1, 1, step.rows),
            TILE_THREADS,
        );
        return Ok(());
    }
    let [most, sums, values] = &scratch.partials;
    push(
        "decode_split",
        &[most, sums, values],
        Size3::new(splits, 1, step.rows),
        SPLIT_THREADS,
    );
    graph.push(dispatch(
        PipelineKey::new("nemo_dsa_mqa_decode_reduce"),
        [most, sums, values, output].map(Buffer::clone).to_vec(),
        &params,
        Size3::new(dims.query_heads, step.rows, 1),
        GROUP_THREADS,
    ));
    Ok(())
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests {
    use super::*;
    use crate::nemochonk::dimensions::NEMO_95B;

    /// The keys above the lowest that is selected, then the first of those at it.
    fn best(scores: &[f32], count: usize) -> Vec<u32> {
        let mut sorted = scores.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let lowest = sorted[count - 1];
        let at = |wanted: fn(&f32, &f32) -> bool| {
            let found = scores.iter().zip(0u32..);
            found.filter_map(move |(score, key)| wanted(score, &lowest).then_some(key))
        };
        at(f32::gt).chain(at(f32::eq)).take(count).collect()
    }

    /// The one best key is alone in the highest bin of every pass, and few of a
    /// pass's keys are missing after it: a thread that saw another's result as
    /// the state before it would choose that bin too.
    #[test]
    fn a_rows_keys_are_the_same_every_time() {
        const AGAIN: usize = 16_000;
        let device = Device::new().unwrap();
        let count = NEMO_95B.selected_keys;
        let position = count + 9;
        let scratch = SparseScratch::new(&device, &NEMO_95B, 1, position + 1).unwrap();
        let mut scores: Vec<f32> = (0..=position)
            .map(|key| 1.0 + (key * 7919 % (position + 1)) as f32 / 4096.0)
            .collect();
        scores[77] = 1e6;
        let written = device.buffer_with(&scores).unwrap();
        let scratch = SparseScratch {
            scores: written,
            ..scratch
        };
        let selected: Vec<Buffer> = (0..AGAIN)
            .map(|_| device.buffer(count as usize * 4, Storage::Shared).unwrap())
            .collect();
        let mut graph = CommandGraph::new();
        for selected in &selected {
            select_one(&mut graph, &NEMO_95B, position, selected, &scratch);
        }
        device.run(&graph).unwrap();
        let want = best(&scores, count as usize);
        let other = selected
            .iter()
            .filter(|got| got.read::<u32>().unwrap() != want);
        assert_eq!(other.count(), 0, "of {AGAIN} selections");
    }
}
