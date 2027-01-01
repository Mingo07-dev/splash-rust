//! NemoChonk's attention layers over decode steps and prompts, with all keys
//! and past those they attend to, against the CPU.
//!
//! Run: `SPLASH_RUST_NEMO_GGUF=<path> cargo test -p splash-model --release --test nemo_attention -- --ignored --nocapture`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::slice::from_ref;

use common::nemo::{HIDDEN, Nemo, rows_of};
use common::relative_error;
use splash_metal::{Buffer, CommandGraph};
use splash_model::nemochonk::dimensions::NEMO_95B;
use splash_model::nemochonk::kv::KvState;
use splash_model::nemochonk::weights::{MixerWeights, SparseAttentionWeights};
use splash_model::ops::{
    SparseScratch, Target, attend_keys, float_projection, layer_norm_rows, select_keys, selects,
    store_keys,
};
use splash_model::reference::{SparseAttention, SparseKeys, best_scores, from_8_bits, in_8_bits};

const LAYER: u32 = 7;
/// Its place among the attention layers.
const INDEX: usize = 1;
const PACKED: usize = 4608;
const HEADS: usize = 4096;
const INDEXER: usize = 128;
const QUERIES: usize = 512;
const SELECTED: usize = 2048;
const TOKENS: u32 = 2300;
/// Four times the tokens the family is offered with.
const LONGEST: u32 = 1 << 19;
/// A score that is as good as the last one selected, relative to it.
const NEAR: f32 = 0.01;

struct Attention<'a> {
    nemo: &'a Nemo,
    weights: SparseAttentionWeights,
    scratch: SparseScratch,
}

/// What a step left.
struct Step {
    packed: Vec<f32>,
    index: Vec<f32>,
    queries: Vec<f32>,
    weights: Vec<f32>,
    selected: Vec<u32>,
    output: Vec<f32>,
}

impl Attention<'_> {
    fn run(&self, state: &mut KvState, input: &[f32]) -> Step {
        let (nemo, weights) = (self.nemo, &self.weights);
        let count = input.len() / HIDDEN;
        let rows = count as u32;
        let step = state.step(rows).unwrap();
        let at = (&step, INDEX);
        let packed = nemo.project(&weights.qkv, input, count);
        let index = nemo.project(from_ref(&weights.indexer_key), input, count);
        nemo.run(|g| store_keys(g, &NEMO_95B, weights, at, [&packed, &index]));
        let mut left = Step {
            packed: rows_of(&packed, count, PACKED),
            index: rows_of(&index, count, INDEXER),
            queries: Vec::new(),
            weights: Vec::new(),
            selected: Vec::new(),
            output: Vec::new(),
        };
        if selects(&NEMO_95B, &step) {
            let lanes = count.next_multiple_of(8);
            let mut padded = input.to_vec();
            padded.resize(lanes * HIDDEN, 0.0);
            let input = nemo.bf16(&padded);
            let normalized = nemo.room(count * HIDDEN);
            let head_weights = nemo.device.buffer_with(&vec![f32::NAN; lanes * 8]).unwrap();
            let norm = &weights.indexer_query_norm;
            nemo.run(|g| {
                layer_norm_rows(g, norm, 1e-6, [&input, &normalized], rows);
                let target = Target::f32(&head_weights, 8);
                float_projection(g, &weights.indexer_weights, &input, target, rows).unwrap();
            });
            let normalized = rows_of(&normalized, count, HIDDEN);
            let queries = nemo.project(from_ref(&weights.indexer_query), &normalized, count);
            let read = [&queries, &head_weights];
            let mut graph = CommandGraph::new();
            select_keys(&mut graph, &NEMO_95B, at, read, &self.scratch).unwrap();
            let took = nemo.device.run(&graph).unwrap();
            println!(
                "selecting for {rows} rows to {} tokens: {:.0?}, a command at most {:.0?}",
                step.tokens(),
                took.gpu_time,
                took.longest_buffer,
            );
            left.queries = rows_of(&queries, count, QUERIES);
            left.weights = head_weights.read().unwrap();
            left.selected = self.scratch.selected.read().unwrap();
        }
        let output = nemo.room(count * HEADS);
        nemo.run(|g| attend_keys(g, &NEMO_95B, at, [&packed, &output], &self.scratch).unwrap());
        state.accept(rows).unwrap();
        left.output = rows_of(&output, count, HEADS);
        left
    }

    /// Runs the next rows and checks what they store, select and read. Gives the
    /// largest error of a head's row.
    fn check(&self, reference: &SparseAttention, state: &mut KvState, input: &[f32]) -> f32 {
        let first = state.committed() as usize;
        let rows = input.len() / HIDDEN;
        let step = self.run(state, input);
        let stored = stored_rows(state);
        for row in 0..rows {
            let packed = &step.packed[row * PACKED..][..PACKED];
            let exact = reference.rows(packed, &step.index[row * INDEXER..][..INDEXER]);
            let at = first + row;
            assert_rounded(&stored.keys[at * 256..][..256], &exact.keys);
            assert_rounded(&stored.values[at * 256..][..256], &exact.values);
            assert_rounded(&stored.index[at * INDEXER..][..INDEXER], &exact.index);
        }
        let mut worst = 0f32;
        // The first and the last rows: the CPU is slow.
        for row in (0..rows).filter(|row| *row < 2 || row + 2 >= rows) {
            let tokens = first + row + 1;
            let packed = &step.packed[row * PACKED..][..PACKED];
            let positions = if tokens > SELECTED {
                let queries = &step.queries[row * QUERIES..][..QUERIES];
                let weights = &step.weights[row * 8..][..4];
                let scores = reference.scores(&stored, tokens, queries, weights);
                let selected = &step.selected[row * SELECTED..][..SELECTED];
                selection(selected, &scores, true)
            } else {
                (0..tokens).collect()
            };
            let want = reference.attend(&stored, packed, &positions);
            let got = &step.output[row * HEADS..][..HEADS];
            worst = worst.max(relative_error(got, &want, 256));
        }
        worst
    }
}

/// The rows of the layer's slots.
fn stored_rows(state: &KvState) -> SparseKeys {
    let layer = &state.layers()[INDEX];
    let values = |bytes: &Buffer, scales: &Buffer, width: usize| {
        let tokens = state.committed() as usize;
        let bytes: Vec<u8> = bytes.view(0, tokens * width).unwrap().read().unwrap();
        let scales: Vec<u8> = scales.read().unwrap();
        from_8_bits(&bytes, &scales)
    };
    SparseKeys {
        keys: values(&layer.keys, &layer.key_scales, 256),
        values: values(&layer.values, &layer.value_scales, 256),
        index: values(&layer.index, &layer.index_scales, INDEXER),
    }
}

fn reference(nemo: &Nemo) -> SparseAttention<'static> {
    SparseAttention {
        dims: &NEMO_95B,
        key_norm: ["weight", "bias"]
            .map(|part| nemo.tensor(LAYER, &format!("indexer.k_norm.{part}"), INDEXER)),
    }
}

/// Puts random rows in the first `tokens` slots of the layer.
fn fill(state: &mut KvState, tokens: u32) {
    let layer = &state.layers()[INDEX];
    let count = tokens as usize;
    let mut random = 1u64;
    let mut write = |bytes: &Buffer, scales: &Buffer, width: usize| {
        let number = || {
            random = random
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            // Of either sign, and of every exponent but that of NaN.
            let byte = (random >> 40) as u8;
            if byte & 0x78 == 0x78 {
                byte ^ 0x40
            } else {
                byte
            }
        };
        let row: Vec<u8> = std::iter::repeat_with(number).take(count * width).collect();
        bytes.view(0, row.len()).unwrap().write(&row).unwrap();
        // The largest are about 2.
        let scale = vec![120u8; count * width / 128];
        scales.view(0, scale.len()).unwrap().write(&scale).unwrap();
    };
    write(&layer.keys, &layer.key_scales, 256);
    write(&layer.values, &layer.value_scales, 256);
    write(&layer.index, &layer.index_scales, INDEXER);
    state.step(tokens).unwrap();
    state.accept(tokens).unwrap();
}

/// Whether `got` is as near to the `exact` row as 8 bits come. A value halfway
/// between two may go to either: the kernel's quotients are not exact.
fn assert_rounded(got: &[f32], exact: &[f32]) {
    let want = in_8_bits(exact);
    for ((got, want), x) in got.iter().zip(want).zip(exact) {
        let most = (want - x).abs() + x.abs() / 128.0;
        assert!((got - x).abs() <= most, "{got} for {x}, not {want}");
    }
}

/// The keys the layer selected for a row, checked against its scores.
fn selection(got: &[u32], scores: &[f32], in_order: bool) -> Vec<usize> {
    let got: Vec<usize> = got.iter().map(|&at| at as usize).collect();
    let want = best_scores(scores, SELECTED);
    let least = scores[*want.last().unwrap()];
    let mut chosen = vec![false; scores.len()];
    for &at in &got {
        assert!(!std::mem::replace(&mut chosen[at], true), "{at} twice");
    }
    for &at in &want {
        let near = (scores[at] - least).abs() <= NEAR * least.abs();
        assert!(chosen[at] || near, "{at} of {} left out", scores[at]);
    }
    if in_order {
        let turns = got.windows(2).filter(|pair| pair[0] > pair[1]).count();
        assert!(turns <= 1, "{turns} turns");
    }
    got
}

#[test]
#[ignore = "needs the NemoChonk GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn rows_attend_to_the_keys_the_indexer_selects() {
    let nemo = Nemo::open();
    let MixerWeights::SparseAttention(weights) = nemo.layer(LAYER).mixer else {
        panic!("layer {LAYER} is not an attention layer");
    };
    let reference = reference(&nemo);
    let attention = Attention {
        nemo: &nemo,
        weights,
        scratch: SparseScratch::new(&nemo.device, &NEMO_95B, 512, TOKENS).unwrap(),
    };
    let mut state = KvState::new(&nemo.device, &NEMO_95B, TOKENS).unwrap();
    let inputs = nemo.hidden_rows(TOKENS as usize);
    let steps = [1, 3, 20, 40, 512, 512, 512, 440, 7, 1, 1, 8, 9, 70, 1];
    let mut first = 0;
    for rows in steps {
        let input = &inputs[first * HIDDEN..][..rows * HIDDEN];
        let worst = attention.check(&reference, &mut state, input);
        first += rows;
        println!("{rows} rows to {first} tokens: {worst:e}");
        assert!(worst <= 1.01 / 256.0, "{rows} rows to {first} tokens");
    }
}

/// Past the 128K tokens the family is offered with.
#[test]
#[ignore = "needs the NemoChonk GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn rows_attend_to_keys_of_long_histories() {
    let nemo = Nemo::open();
    let MixerWeights::SparseAttention(weights) = nemo.layer(LAYER).mixer else {
        panic!("layer {LAYER} is not an attention layer");
    };
    let reference = reference(&nemo);
    let steps = [1, 8, 31, 2008];
    let rows = steps.iter().sum::<usize>() as u32;
    let attention = Attention {
        nemo: &nemo,
        weights,
        scratch: SparseScratch::new(&nemo.device, &NEMO_95B, rows, LONGEST).unwrap(),
    };
    let inputs = nemo.hidden_rows(rows as usize);
    for tokens in [131_072, 262_144, LONGEST - rows] {
        let mut state = KvState::new(&nemo.device, &NEMO_95B, LONGEST).unwrap();
        fill(&mut state, tokens);
        let mut first = 0;
        for rows in steps {
            let input = &inputs[first * HIDDEN..][..rows * HIDDEN];
            let worst = attention.check(&reference, &mut state, input);
            first += rows;
            println!("{rows} rows to {}: {worst:e}", state.committed());
            assert!(worst <= 1.01 / 256.0, "{rows} rows after {tokens} tokens");
        }
    }
}

#[test]
#[ignore = "needs the NemoChonk GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn a_row_has_the_same_bits_whatever_its_step() {
    let nemo = Nemo::open();
    let MixerWeights::SparseAttention(weights) = nemo.layer(LAYER).mixer else {
        panic!("layer {LAYER} is not an attention layer");
    };
    let attention = Attention {
        nemo: &nemo,
        weights,
        scratch: SparseScratch::new(&nemo.device, &NEMO_95B, 512, TOKENS).unwrap(),
    };
    let inputs = nemo.hidden_rows(TOKENS as usize);
    // Short of the keys a row attends to in parts, around those it attends to
    // at all, and past them.
    for before in [100, 2044, 2200] {
        let run = |steps: &[usize]| {
            let mut state = KvState::new(&nemo.device, &NEMO_95B, TOKENS).unwrap();
            let mut first = 0;
            let mut output = Vec::new();
            for &rows in steps {
                output = attention
                    .run(&mut state, &inputs[first * HIDDEN..][..rows * HIDDEN])
                    .output;
                first += rows;
            }
            output
        };
        let prompt = |steps: &[usize]| -> Vec<usize> {
            let whole = std::iter::repeat_n(512, before / 512);
            let rest = [before % 512];
            whole.chain(rest).chain(steps.iter().copied()).collect()
        };
        let together = run(&prompt(&[8]));
        let alone = run(&prompt(&[1; 8]));
        let pairs = together[7 * HEADS..].iter().zip(&alone);
        let differ = pairs.filter(|(a, b)| a != b).count();
        assert_eq!(differ, 0, "values of {HEADS} after {before} tokens");
    }
}
