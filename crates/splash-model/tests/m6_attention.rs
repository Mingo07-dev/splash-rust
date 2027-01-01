//! M6's attention layers over decode steps and prompts, against the CPU attention.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-model --release --test m6_attention -- --ignored`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::ops::Range;

use common::*;
use splash_metal::Buffer;
use splash_model::ops::{
    ATTENTION_PACKED, Block, LinearOps, MAX_PROMPT_ROWS, SelectionScratch, Tree,
};
use splash_model::qwen4::dimensions::QWEN4_35B;
use splash_model::qwen4::kv::{KvStates, KvStep, PAGE_TOKENS};
use splash_model::qwen4::layers::AttentionLayer;
use splash_model::qwen4::weights::{AttentionWeights, MixerWeights};
use splash_model::reference::{Attention, AttentionHistory, block_scores, select_blocks};
use splash_model::selection::RowMode;

const PACKED: usize = ATTENTION_PACKED as usize;
const WIDTH: usize = 4096;
const HEAD: usize = 256;
const KV_HEADS: usize = 2;
const INDEX_KEY: usize = 128;
const INDEXER_QUERY: usize = 4 * INDEX_KEY;
/// Tokens a lane holds, unless its steps are more: eight pages.
const TOKENS: u32 = 256;
/// Blocks a row selects beside its open one.
const TOP_BLOCKS: usize = 512;
/// One row in so many is checked in steps of more than `TOKENS`.
const LONG_STRIDE: usize = 31;
/// How far from the last selected block's score, relative to it, bf16 queries
/// may swap blocks.
const SCORE_ERROR: f32 = 1e-5;
/// Error of a head's row, relative to its norm.
const KEY_ERROR: f32 = 1e-2;
const HIDDEN_ERROR: f32 = 1e-2;

/// Rows a lane steps and how many of them it accepts.
type LaneStep = (u32, u32);

enum Step {
    Decode(Vec<LaneStep>),
    /// Rows that the attention reads each as in a step of its own.
    Apart(Vec<LaneStep>),
    /// Rows of the first lane's prompt.
    Prompt(u32),
}

impl Step {
    fn lanes(&self) -> Vec<LaneStep> {
        match self {
            Self::Decode(lanes) | Self::Apart(lanes) => lanes.clone(),
            Self::Prompt(rows) => vec![(*rows, *rows)],
        }
    }

    fn rows(&self) -> u32 {
        self.lanes().iter().map(|l| l.0).sum()
    }
}

/// What one step left, its rows and then each lane's.
#[derive(PartialEq)]
struct Outcome {
    packed: Vec<f32>,
    hidden: Vec<f32>,
    output: Vec<f32>,
    raw_keys: Vec<f32>,
    /// Of a decode step, whose rows that end a block leave its key.
    block_keys: Vec<f32>,
    /// Of a step past the dense attention's tokens.
    selection: Option<Selection>,
    lanes: Vec<LaneOutcome>,
}

/// The indexer's queries of a step's rows, and the blocks each attends.
#[derive(PartialEq)]
struct Selection {
    queries: Vec<f32>,
    blocks: Vec<Vec<u32>>,
}

impl Selection {
    /// Of rows that end `ends` tokens of their lanes.
    fn read(scratch: &SelectionScratch, ends: &[u32]) -> Self {
        let rows = ends.len();
        let words: Vec<u32> = scratch.masks.read().unwrap();
        let masks = words.chunks_exact(scratch.mask_words() as usize);
        // Past the open block the mask may name blocks of the tile's later rows.
        let blocks = |(end, mask): (&u32, &[u32])| {
            let blocks = 0..=end / 4;
            blocks
                .filter(|b| mask[*b as usize / 32] >> (b % 32) & 1 == 1)
                .collect()
        };
        let queries = scratch.queries.view(0, rows * INDEXER_QUERY * 2).unwrap();
        Self {
            queries: read_bf16(&queries),
            blocks: ends.iter().zip(masks).map(blocks).collect(),
        }
    }
}

/// A lane's tokens after the step's rows, and its index and open block after
/// those it accepted.
#[derive(PartialEq)]
struct LaneOutcome {
    history: AttentionHistory,
    index: Vec<f32>,
    pending: Vec<f32>,
}

fn attention_weights(m6: &M6, layer: u32) -> AttentionWeights {
    match m6.loader().layer(layer).unwrap().mixer {
        MixerWeights::Attention(weights) => weights,
        MixerWeights::Gdn(_) => panic!("layer {layer} is a GDN layer"),
    }
}

/// The first `tokens` tokens of the lane in its pages.
fn stored_history(step: &KvStep, index: u32, lane: usize, tokens: u32) -> AttentionHistory {
    let layout = &step.layout;
    let first_page = lane as u32 * step.lane_pages;
    let row = |token: u32, tensor: &dyn Fn(u32, u32) -> usize| -> Vec<f32> {
        let page = tensor(index, first_page + token / PAGE_TOKENS);
        let slot = |head: usize| {
            let row = head * PAGE_TOKENS as usize + (token % PAGE_TOKENS) as usize;
            read_bf16(
                &step.extents[0]
                    .view(page + row * HEAD * 2, HEAD * 2)
                    .unwrap(),
            )
        };
        (0..KV_HEADS).flat_map(slot).collect()
    };
    let keys = |layer, page| layout.keys(layer, page);
    let values = |layer, page| layout.values(layer, page);
    AttentionHistory {
        keys: (0..tokens).map(|t| row(t, &keys)).collect(),
        values: (0..tokens).map(|t| row(t, &values)).collect(),
    }
}

fn lane_count(steps: &[Step]) -> usize {
    steps.iter().map(|s| s.lanes().len()).max().unwrap()
}

/// Runs the steps from empty lanes, each on rows of its own.
fn run(
    m6: &M6,
    weights: &AttentionWeights,
    layer: u32,
    mode: RowMode,
    steps: &[Step],
) -> Vec<Outcome> {
    let index = QWEN4_35B.attention_index(layer);
    let layer = AttentionLayer {
        dims: &QWEN4_35B,
        weights,
        index,
        linear: LinearOps {
            cores: m6.device.capabilities().gpu_cores,
            mode,
        },
    };
    let total: u32 = steps.iter().map(Step::rows).sum();
    let inputs = sample(total as usize, HIDDEN, 1.0);
    let lanes: Vec<usize> = (0..lane_count(steps)).collect();
    let most = steps.iter().map(Step::rows).max().unwrap();
    let tokens = total.max(TOKENS);
    let scratch = AttentionLayer::scratch(&[layer], &m6.device, lanes.len(), most, tokens);
    let scratch = scratch.unwrap();
    let mut states = KvStates::new(&m6.device, &QWEN4_35B, lanes.len(), tokens).unwrap();

    let mut first = 0;
    let mut outcomes = Vec::new();
    for of_lanes in steps {
        let rows: Vec<u32> = of_lanes.lanes().iter().map(|l| l.0).collect();
        let count = of_lanes.rows() as usize;
        let mut input = inputs[first * HIDDEN..][..count * HIDDEN].to_vec();
        first += count;
        input.resize(count.next_multiple_of(8) * HIDDEN, 0.0);
        let input = m6.device.buffer_with(&to_bf16(&input)).unwrap();
        let output = m6.bf16(count.next_multiple_of(8) * HIDDEN);
        let step = match of_lanes {
            Step::Decode(_) => {
                let block = Block::chains(&m6.device, &rows).unwrap();
                states.step(&m6.device, &lanes, block)
            }
            Step::Apart(_) => {
                let trees: Vec<_> = rows.iter().map(|&r| Tree::chain(r).unwrap()).collect();
                let block = Block::rows_apart(&m6.device, &trees).unwrap();
                states.step(&m6.device, &lanes, block)
            }
            Step::Prompt(rows) => {
                let block = Block::prompt(&m6.device, *rows).unwrap();
                states.prefill(&m6.device, 0, block, &[])
            }
        };
        let step = step.unwrap();
        m6.run(|g| {
            step.rope_tables(g);
            layer.decode(g, &step, &input, &output, &scratch).unwrap()
        });

        let rows_of = |buffer: &Buffer, columns: usize, from: usize| {
            let row = columns * 2;
            read_bf16(&buffer.view(from * row, count * row).unwrap())
        };
        let raw_from = (index * step.layer_rows) as usize;
        let mut outcome = Outcome {
            packed: rows_of(&scratch.packed, PACKED, 0),
            hidden: rows_of(&scratch.hidden, WIDTH, 0),
            output: rows_of(&output, HIDDEN, 0),
            raw_keys: rows_of(&step.raw_keys, INDEX_KEY, raw_from),
            block_keys: match of_lanes {
                Step::Decode(_) | Step::Apart(_) => rows_of(&step.block_keys, INDEX_KEY, raw_from),
                Step::Prompt(_) => Vec::new(),
            },
            selection: (step.most_tokens() > QWEN4_35B.dense_tokens()).then(|| {
                let scratch = &scratch.sparse.as_ref().unwrap().selection;
                let lanes = step.lanes.iter().map(|l| l.committed).zip(&rows);
                let ends = lanes.flat_map(|(first, rows)| first + 1..=first + rows);
                Selection::read(scratch, &ends.collect::<Vec<_>>())
            }),
            lanes: Vec::new(),
        };
        match of_lanes {
            Step::Decode(lanes) | Step::Apart(lanes) => {
                let paths: Vec<u32> = lanes.iter().map(|l| (1 << l.1) - 1).collect();
                m6.run(|g| states.accept(&m6.device, g, &step, &paths).unwrap());
            }
            Step::Prompt(_) => states.keep_prefill(&step),
        }
        for (lane, of_step) in step.lanes.iter().enumerate() {
            let layout = &step.layout;
            let view = |buffer: &Buffer, at, bytes| read_bf16(&buffer.view(at, bytes).unwrap());
            let page = lane as u32 * step.lane_pages;
            let blocks = (states.committed(lane) / 4) as usize;
            let pending = index as usize * layout.pending_bytes;
            outcome.lanes.push(LaneOutcome {
                history: stored_history(&step, index, lane, of_step.committed + rows[lane]),
                index: view(
                    &step.extents[0],
                    layout.index(index, page),
                    blocks * layout.index_key,
                ),
                pending: view(&of_step.next_pending, pending, layout.pending_bytes),
            });
        }
        outcomes.push(outcome);
    }
    outcomes
}

/// What the reference holds for a lane.
#[derive(Clone, Default)]
struct LaneReference {
    history: AttentionHistory,
    /// Every accepted token's raw indexer key.
    raw_keys: Vec<f32>,
}

/// Checks the steps' rows, pages and indexes, each from what the GPU projected
/// for it. `tables`: whether the layer's output projection reads a table,
/// which the attention then fills, from three rows on.
fn check(m6: &M6, layer: u32, tables: bool, steps: &[Step]) {
    let weights = attention_weights(m6, layer);
    let linear = LinearOps {
        cores: m6.device.capabilities().gpu_cores,
        mode: RowMode::Shared,
    };
    let tabulated = [1, 3].map(|rows| linear.takes_table(&[&weights.output], rows).unwrap());
    println!("layer {layer}: output tables from one and three rows on: {tabulated:?}");
    assert_eq!(tabulated[1], tables, "layer {layer}: tables");
    let outcomes = run(m6, &weights, layer, RowMode::Shared, steps);
    let again = run(m6, &weights, layer, RowMode::Shared, steps);
    assert!(outcomes == again, "layer {layer}: a second run differs");

    let reference = reference_attention(m6, layer);
    let checked: Vec<usize> = (0..HIDDEN).step_by(7).collect();
    let name = format!("blk.{layer}.attn_output.weight");
    let dense = m6.stored(&name, WIDTH, checked.iter().copied());
    let mut lanes = vec![LaneReference::default(); lane_count(steps)];
    let (mut worst_hidden, mut worst_key, mut worst_index) = (0f32, 0f32, 0f32);
    for (number, (of_lanes, outcome)) in steps.iter().zip(&outcomes).enumerate() {
        let label = format!("layer {layer}, step {number}");
        let mut first = 0;
        for (lane, &(rows, accepted)) in of_lanes.lanes().iter().enumerate() {
            let label = format!("{label}, lane {lane}");
            let LaneReference { history, raw_keys } = &mut lanes[lane];
            let committed = history.keys.len();
            let stride = if rows > TOKENS { LONG_STRIDE } else { 1 };
            for row in first..first + rows as usize {
                let packed = &outcome.packed[row * PACKED..][..PACKED];
                reference.push(history, packed);
                if (row - first) % stride != 0 && row + 1 != first + rows as usize {
                    continue;
                }
                let tokens = history.keys.len();
                let attended: Vec<usize> = match &outcome.selection {
                    Some(selection) => {
                        let blocks = &selection.blocks[row];
                        blocks
                            .iter()
                            .flat_map(|&b| (4 * b as usize..tokens).take(4))
                            .collect()
                    }
                    None => (0..tokens).collect(),
                };
                let want = reference.read(history, packed, &attended);
                let error = relative_error(&outcome.hidden[row * WIDTH..][..WIDTH], &want, HEAD);
                assert!(error <= HIDDEN_ERROR, "{label}, row {row}: {error}");
                worst_hidden = worst_hidden.max(error);
            }
            let got = &outcome.lanes[lane];
            assert!(got.history.values == history.values, "{label}: values");
            let error = relative_error(&got.history.keys.concat(), &history.keys.concat(), HEAD);
            assert!(error <= KEY_ERROR, "{label}: keys {error}");
            worst_key = worst_key.max(error);

            let kept = committed + accepted as usize;
            history.truncate(kept);
            let accepted = accepted as usize * INDEX_KEY;
            raw_keys.extend(&outcome.raw_keys[first * INDEX_KEY..][..accepted]);
            let of_lane = first..first + rows as usize;
            first = of_lane.end;
            let (blocks, open) = raw_keys.as_chunks::<{ 4 * INDEX_KEY }>();
            let keys = blocks.iter().enumerate();
            let want: Vec<f32> = keys
                .flat_map(|(b, raw)| reference.block_key(raw, 4 * b as u32))
                .collect();
            let error = relative_error(&got.index, &want, INDEX_KEY);
            assert!(error <= KEY_ERROR, "{label}: index {error}");
            worst_index = worst_index.max(error);
            if let Some(selection) = &outcome.selection {
                let index = match of_lanes {
                    Step::Prompt(_) => got.index.clone(),
                    Step::Decode(_) | Step::Apart(_) => {
                        // Rows also read the blocks of rows not accepted.
                        let keys = outcome.block_keys.as_chunks::<INDEX_KEY>().0;
                        let own = (committed..).zip(&keys[of_lane.clone()]);
                        let own = own.filter(|(token, _)| (token + 1).is_multiple_of(4));
                        let mut index = got.index[..committed / 4 * INDEX_KEY].to_vec();
                        index.extend(own.flat_map(|(_, key)| key));
                        index
                    }
                };
                check_selection(&label, selection, of_lane, committed, &index);
            }
            let (pending, rest) = got.pending.split_at(open.len());
            assert!(pending == open, "{label}: open block");
            assert!(rest.iter().all(|&x| x == 0.0), "{label}: past the block");
        }
        assert_projects(
            &label,
            &outcome.output,
            &outcome.hidden,
            &dense,
            HIDDEN,
            &checked,
            BF16_ERROR,
        );
    }
    let tokens: Vec<usize> = lanes.iter().map(|l| l.history.keys.len()).collect();
    println!(
        "layer {layer}, {tokens:?} tokens: hidden {worst_hidden:e}, keys {worst_key:e}, \
         index {worst_index:e}"
    );
}

/// Each row attends the blocks of its highest scores, by the queries and the
/// index the GPU left, but for blocks that score as the last one chosen.
fn check_selection(
    label: &str,
    selection: &Selection,
    rows: Range<usize>,
    committed: usize,
    index: &[f32],
) {
    let queries = &selection.queries.as_chunks::<INDEXER_QUERY>().0[rows.clone()];
    let rows = queries.iter().zip(&selection.blocks[rows]);
    for (row, (queries, got)) in rows.enumerate() {
        let complete = (committed + row + 1) / 4;
        let scores = block_scores(queries, &index[..complete * INDEX_KEY], INDEX_KEY);
        let mut want = select_blocks(&scores, TOP_BLOCKS);
        let open = want.pop().unwrap();
        let (got, named) = match got.split_last() {
            Some((&last, got)) if last == open => (got, true),
            _ => (got.as_slice(), false),
        };
        // A decode row need not name an open block without tokens.
        let empty = (committed + row + 1).is_multiple_of(4);
        assert!(named || empty, "{label}, row {row}: open block");
        assert_eq!(got.len(), want.len(), "{label}, row {row}: blocks");
        let chosen = want.iter().map(|&b| scores[b as usize]);
        let last = chosen.fold(f32::INFINITY, f32::min);
        for &block in got.iter().filter(|b| !want.contains(b)) {
            let score = scores[block as usize];
            let near = (score - last).abs() <= SCORE_ERROR * last.abs();
            assert!(
                near,
                "{label}, row {row}: block {block}, {score} for {last}"
            );
        }
    }
}

/// The indexer's queries of a step, from the layer's input.
fn check_queries(m6: &M6, layer: u32, reference: &Attention, input: &[f32], got: &[f32], at: u32) {
    let name = format!("blk.{layer}.indexer.q_proj.weight");
    let dense = m6.stored(&name, HIDDEN, 0..INDEXER_QUERY);
    let rows = input
        .as_chunks::<HIDDEN>()
        .0
        .iter()
        .zip(got.as_chunks::<INDEXER_QUERY>().0);
    for (row, (input, got)) in (0..).zip(rows).step_by(LONG_STRIDE) {
        let raw = dense.as_chunks::<HIDDEN>().0.iter();
        let raw = raw.map(|w| w.iter().zip(input).map(|(w, x)| w * x).sum::<f32>());
        let want = reference.block_queries(&raw.collect::<Vec<_>>(), at + row);
        let error = relative_error(got, &want, INDEX_KEY);
        assert!(
            error <= KEY_ERROR,
            "layer {layer}, row {row}: queries {error}"
        );
    }
}

/// The raw keys come from the layer's input, which the checks take as given.
#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn raw_indexer_keys_are_the_projected_rows() {
    let m6 = M6::open();
    let weights = attention_weights(&m6, 3);
    let steps = [Step::Decode(vec![(5, 5)])];
    let outcome = &run(&m6, &weights, 3, RowMode::Shared, &steps)[0];
    let outputs: Vec<usize> = (0..INDEX_KEY).collect();
    let dense = m6.stored("blk.3.indexer.k_proj.weight", HIDDEN, 0..INDEX_KEY);
    let input = sample(5, HIDDEN, 1.0);
    let got = &outcome.raw_keys;
    assert_projects(
        "raw keys", got, &input, &dense, INDEX_KEY, &outputs, BF16_ERROR,
    );
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn single_rows_then_blocks_attend_across_pages() {
    let m6 = M6::open();
    // Single rows over the first page's end, a block over the second's.
    let mut lanes = vec![(1, 1); 35];
    lanes.extend([(8, 5), (3, 3), (16, 10), (2, 2), (16, 16), (7, 1), (9, 9)]);
    let steps: Vec<Step> = lanes.iter().map(|&l| Step::Decode(vec![l])).collect();
    check(&m6, 3, true, &steps);
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn a_prompt_goes_into_the_pages_at_once() {
    let m6 = M6::open();
    let decode = |rows, accepted| Step::Decode(vec![(rows, accepted)]);
    // Chunks that leave a block open, end one, and end none.
    let steps = [
        Step::Prompt(42),
        Step::Prompt(130),
        Step::Prompt(1),
        Step::Prompt(33),
        decode(5, 3),
        Step::Prompt(2),
        decode(16, 16),
    ];
    check(&m6, 3, true, &steps);
    check(&m6, 11, false, &steps);
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn a_long_prompt_attends_the_blocks_it_selects() {
    let m6 = M6::open();
    // The second chunk is the first to select, one more is a single row.
    let rows = [2040, 30, 1, 513, 8, 400];
    let steps = rows.map(Step::Prompt);
    check(&m6, 3, true, &steps);
    check(&m6, 11, false, &steps);

    let weights = attention_weights(&m6, 3);
    let outcomes = run(&m6, &weights, 3, RowMode::Shared, &steps);
    let input = sample(2992, HIDDEN, 1.0);
    let got = &outcomes[3].selection.as_ref().unwrap().queries;
    let (first, rows) = (2071, 513);
    let input = &input[first * HIDDEN..][..rows * HIDDEN];
    check_queries(
        &m6,
        3,
        &reference_attention(&m6, 3),
        input,
        got,
        first as u32,
    );
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn decode_rows_past_the_dense_tokens_attend_the_blocks_they_select() {
    let m6 = M6::open();
    let decode = |lanes: &[LaneStep]| Step::Decode(lanes.to_vec());
    // The third step is the first to select, and drops blocks it ends.
    let one_lane = [
        Step::Prompt(2040),
        decode(&[(8, 8)]),
        decode(&[(16, 5)]),
        decode(&[(1, 1)]),
        decode(&[(1, 1)]),
        decode(&[(3, 3)]),
        decode(&[(9, 9)]),
        Step::Prompt(700),
        decode(&[(16, 16)]),
        decode(&[(1, 1)]),
        decode(&[(8, 1)]),
    ];
    // Beside lanes that keep every block.
    let lanes = [
        Step::Prompt(2040),
        Step::Prompt(60),
        decode(&[(1, 1), (16, 9), (3, 3)]),
        decode(&[(16, 12), (1, 1), (9, 2)]),
        decode(&[(5, 5), (2, 2), (1, 1)]),
    ];
    for steps in [&one_lane[..], &lanes[..]] {
        check(&m6, 3, true, steps);
        check(&m6, 11, false, steps);
    }
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn lanes_of_one_step_keep_to_their_own_pages() {
    let m6 = M6::open();
    let steps = [
        vec![(1, 1), (16, 16), (6, 3)],
        vec![(12, 9), (1, 1), (3, 3)],
        vec![(2, 2), (16, 16), (14, 1)],
        vec![(1, 1), (5, 4), (1, 1)],
    ]
    .map(Step::Decode);
    // Q8_0 output planes, then F16 ones, which read rows and no table.
    check(&m6, 7, true, &steps);
    check(&m6, 11, false, &steps);
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn rows_apart_attend_as_the_reference_does() {
    let m6 = M6::open();
    let apart = |lanes: &[LaneStep]| Step::Apart(lanes.to_vec());
    // Few tokens, then past those that the dense attention reads.
    let one_lane = [
        apart(&[(5, 3)]),
        apart(&[(8, 8)]),
        Step::Prompt(2025),
        apart(&[(8, 8)]),
        apart(&[(8, 5)]),
        Step::Prompt(700),
        apart(&[(1, 1)]),
        apart(&[(8, 2)]),
    ];
    // Beside a lane that keeps every block.
    let lanes = [
        Step::Prompt(2046),
        apart(&[(5, 3), (3, 3)]),
        apart(&[(7, 7), (1, 1)]),
    ];
    for steps in [&one_lane[..], &lanes[..]] {
        check(&m6, 3, true, steps);
        check(&m6, 11, false, steps);
    }
}

/// The reference is the tile of a chain's step, of which a row alone attends
/// the same tokens.
#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn rows_apart_leave_the_bits_of_a_chains_single_rows() {
    let m6 = M6::open();
    let weights = attention_weights(&m6, 3);
    // The hidden rows of `decode` steps after a prompt.
    let hidden = |prompt: u32, decode: Vec<Step>| -> Vec<f32> {
        let full = (0..prompt / MAX_PROMPT_ROWS).map(|_| Step::Prompt(MAX_PROMPT_ROWS));
        let mut steps: Vec<Step> = full.collect();
        steps.push(Step::Prompt(prompt % MAX_PROMPT_ROWS));
        let prompts = steps.len();
        steps.extend(decode);
        let outcomes = run(&m6, &weights, 3, RowMode::Independent, &steps);
        let decoded = outcomes.into_iter().skip(prompts);
        decoded.flat_map(|outcome| outcome.hidden).collect()
    };
    // Few tokens, more splits, the step that is the first to select, and full
    // lists.
    for prompt in [3, 100, 700, 2040, 6000] {
        let single = (0..16).map(|_| Step::Decode(vec![(1, 1)])).collect();
        let apart = (0..2).map(|_| Step::Apart(vec![(8, 8)])).collect();
        let (single, apart) = (hidden(prompt, single), hidden(prompt, apart));
        assert_eq!((single.len(), apart.len()), (16 * WIDTH, 16 * WIDTH));
        let pairs = single.iter().zip(&apart);
        let differ = pairs.filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(differ, 0, "after {prompt}");
    }
}
