//! The draft's own kernels on constructed rows, which need no model: its
//! convolutions, its attention over the ring and the block, and its selector,
//! each against the CPU reference.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::rows::{self, run};
use common::{BF16_ERROR, assert_close, read_bf16, relative_error, to_bf16};
use splash_gguf::TensorType;
use splash_metal::{Buffer, CommandGraph, Device};
use splash_model::ops::{
    CANDIDATES, Columns, ConvStage, DRAFT_HEAD, DRAFT_PAIRS, DRAFT_ROWS, DRAFT_WINDOW,
    DraftAttention, DraftHeads, HeadNorms, NormEpsilon, PROPOSED, Rotation, SELECTOR_RANK,
    SelectorScratch, draft_conv, draft_rope_tables, draft_select, rms_norm_with,
};
use splash_model::planes::Floats;
use splash_model::reference::{AttentionHistory, DraftConv, DraftLayer, DraftRules, rms_norm};

const ROWS: usize = DRAFT_ROWS as usize;
const HIDDEN: usize = 2048;
const HEAD: usize = DRAFT_HEAD as usize;

fn bf16(device: &Device, values: &[f32]) -> Buffer {
    device.buffer_with(&to_bf16(values)).unwrap()
}

fn floats(device: &Device, values: &[f32], columns: usize) -> Floats {
    Floats {
        dtype: TensorType::BF16,
        rows: (values.len() / columns) as u32,
        columns: columns as u32,
        buffer: bf16(device, values),
    }
}

/// Values of no regular pattern in about [-scale, scale], as bf16 holds them.
fn noise(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    read_back(&rows::noise(count, seed, scale))
}

/// The values as bf16 holds them.
fn read_back(values: &[f32]) -> Vec<f32> {
    let bits = to_bf16(values).into_iter();
    bits.map(splash_model::float::bf16_to_f32).collect()
}

#[test]
fn convolutions_mix_a_row_with_the_one_before() {
    let device = Device::new().unwrap();
    let conv = DraftConv {
        base: noise(4 * HIDDEN, 1, 1.0),
        kernel: Vec::new(),
    };
    let base = floats(&device, &conv.base, HIDDEN);
    let rows = noise(ROWS * HIDDEN, 2, 3.0);
    let dynamic = noise(ROWS * 4 * HIDDEN / 16, 3, 0.5);
    let (input, weights) = (bf16(&device, &rows), bf16(&device, &dynamic));
    let mixed = bf16(&device, &vec![f32::NAN; rows.len()]);
    run(&device, |g| {
        draft_conv(g, &input, &weights, &base, ConvStage::Before, &mixed);
    });
    let want = conv.apply(0, &rows, &dynamic, HIDDEN);
    assert_close("before", &read_bf16(&mixed), &want, BF16_ERROR, 1e-5);

    // Added to the residual in place, as the layers do.
    let residual = noise(rows.len(), 4, 2.0);
    let output = bf16(&device, &residual);
    let stage = ConvStage::After { residual: &output };
    run(&device, |g| {
        draft_conv(g, &input, &weights, &base, stage, &output);
    });
    let branch = conv.apply(1, &rows, &dynamic, HIDDEN);
    let want: Vec<f32> = residual.iter().zip(branch).map(|(x, b)| x + b).collect();
    assert_close("after", &read_bf16(&output), &want, BF16_ERROR, 1e-5);
}

/// M6's draft and Muse Glimmer's.
const M6: DraftHeads = DraftHeads {
    query: 16,
    kv: 2,
    causal: true,
    epsilon: NormEpsilon::E6,
};
const GLIMMER: DraftHeads = DraftHeads {
    query: 32,
    kv: 8,
    causal: false,
    epsilon: NormEpsilon::E5,
};

/// A layer that only its head norms and its ring's rows, of as many
/// `key_values`, make.
fn attention_layer(key_values: usize) -> DraftLayer {
    let none = || DraftConv {
        base: Vec::new(),
        kernel: Vec::new(),
    };
    let norm = |seed| {
        let norm: Vec<f32> = noise(HEAD, seed, 0.4).iter().map(|x| x + 1.0).collect();
        read_back(&norm)
    };
    DraftLayer {
        attention_norm: vec![1.0; HIDDEN],
        attention_conv: none(),
        query: Vec::new(),
        key_value: vec![0.0; key_values * HIDDEN],
        query_norm: norm(5),
        key_norm: norm(6),
        output: Vec::new(),
        mlp_norm: Vec::new(),
        mlp_conv: none(),
        gate: Vec::new(),
        up: Vec::new(),
        down: Vec::new(),
    }
}

fn rules(heads: DraftHeads) -> DraftRules {
    let pairs = DRAFT_PAIRS as f32;
    let frequency = |pair| 1e7f32.powf(-(pair as f32) / pairs);
    DraftRules {
        inverse_frequencies: (0..DRAFT_PAIRS).map(frequency).collect(),
        window: DRAFT_WINDOW as usize,
        causal: heads.causal,
        epsilon: heads.epsilon.value(),
    }
}

#[test]
fn a_block_attends_the_last_window_and_its_rows_before() {
    check_attention(M6, 1.0);
}

#[test]
fn a_block_that_is_not_causal_attends_all_its_rows() {
    check_attention(GLIMMER, 1.0);
}

/// Mean squares near 1e-6: the epsilon is most of what a norm divides by.
#[test]
fn heads_as_small_as_the_epsilon_are_normed_by_it() {
    check_attention(M6, 2e-3);
    check_attention(GLIMMER, 2e-3);
}

/// The context goes into the ring in uneven parts, and a block after each is
/// checked: the ring part empty, full, and past its end. The queries and keys
/// are in about [-scale, scale].
fn check_attention(heads: DraftHeads, scale: f32) {
    let device = Device::new().unwrap();
    let cores = device.capabilities().gpu_cores;
    let attention = DraftAttention::new(heads, cores).unwrap();
    let (query_width, kv_width) = (heads.query as usize * HEAD, heads.kv as usize * HEAD);
    let width = query_width + 2 * kv_width;
    let (layer, rules) = (attention_layer(2 * kv_width), rules(heads));
    let norms = [&layer.query_norm, &layer.key_norm].map(|n| floats(&device, n, HEAD));
    let inverse = device.buffer_with(&rules.inverse_frequencies).unwrap();
    let tables = |graph: &mut CommandGraph, start: u32, rows: u32| {
        let positions: Vec<u32> = (start..start + rows).collect();
        let positions = device.buffer_with(&positions).unwrap();
        let table = vec![f32::NAN; (rows * DRAFT_PAIRS) as usize];
        let [cosine, sine] = [0, 1].map(|_| device.buffer_with(&table).unwrap());
        draft_rope_tables(graph, &positions, &inverse, &cosine, &sine, rows);
        [cosine, sine]
    };
    let ring = attention.ring(&device).unwrap();
    let scratch = attention.scratch(&device).unwrap();
    let mut history = AttentionHistory::default();
    let mut length = 0;
    for (part, rows) in [0, 1, 7, 1500, 540, 3, 2048, 8].into_iter().enumerate() {
        let context = noise(rows as usize * 2 * kv_width, 7 + part as u64, scale);
        let packed = noise(ROWS * width, 70 + part as u64, scale);
        for row in context.chunks_exact(2 * kv_width) {
            layer.push(&mut history, row, &rules);
        }
        run(&device, |g| {
            if rows > 0 {
                let [cosine, sine] = &tables(g, length, rows);
                let packed = bf16(&device, &context);
                let rotation = Rotation { cosine, sine };
                attention.follow(g, &packed, &norms[1], rotation, &ring, length, rows);
            }
            length += rows;
            let [cosine, sine] = &tables(g, length, DRAFT_ROWS);
            let (rotation, [query, key]) = (Rotation { cosine, sine }, &norms);
            let norms = HeadNorms { query, key };
            let packed = bf16(&device, &packed);
            attention.attend(g, &packed, norms, rotation, &ring, length, &scratch);
        });
        let got = &read_bf16(&scratch.queries)[..ROWS * query_width];
        let rows = packed.chunks(width);
        let (queries, key_values): (Vec<_>, Vec<_>) = rows.map(|r| r.split_at(query_width)).unzip();
        let want = layer.attend(&history, &queries.concat(), &key_values.concat(), &rules);
        let error = relative_error(got, &want, HEAD);
        println!("{heads:?} after {length} tokens: off by {error:.1e}");
        assert!(error < 0.01, "after {length} tokens: off by {error}");
    }
}

/// Rows of both models' widths, of ordinary values and as small as the epsilons.
#[test]
fn rows_are_normed_by_either_epsilon() {
    let device = Device::new().unwrap();
    for (epsilon, width) in [(NormEpsilon::E6, HIDDEN), (NormEpsilon::E5, 6656)] {
        let weight = noise(width, 8, 0.4)
            .iter()
            .map(|x| x + 1.0)
            .collect::<Vec<_>>();
        let weight = read_back(&weight);
        let bound = floats(&device, &weight, width);
        for (rows, scale) in [(1, 1.0), (8, 40.0), (300, 1.0), (8, 1e-3)] {
            let input = noise(rows * width, 9, scale);
            let (from, to) = (bf16(&device, &input), bf16(&device, &input));
            run(&device, |g| {
                rms_norm_with(g, epsilon, &from, &bound, &to, rows as u32);
            });
            let want = rms_norm(&input, &weight, epsilon.value());
            let label = format!("{rows} rows of {width} of {scale}");
            assert_close(&label, &read_bf16(&to), &want, BF16_ERROR, 0.0);
        }
    }
}

#[test]
fn candidates_are_the_best_logits_and_their_pairs_scored() {
    candidates_of(&(0..5000).collect::<Vec<_>>());
}

#[test]
fn candidates_of_a_part_of_the_vocabulary_keep_their_tokens() {
    let tokens = (0..3000).chain((3000..4200).step_by(3)).chain(4200..5000);
    candidates_of(&tokens.collect::<Vec<_>>());
}

/// Checks the candidates by logits of these `tokens` of 5000.
fn candidates_of(tokens: &[u32]) {
    const VOCABULARY: usize = 5000;
    const RANK: usize = SELECTOR_RANK as usize;
    let device = Device::new().unwrap();
    let columns = Columns::new(&device, tokens).unwrap();
    let row_width = tokens.len();
    let mut logits = noise(ROWS * row_width, 90, 20.0);
    // A tie for the best: the lower id is first.
    logits[row_width + 3500] = 30.0;
    logits[row_width + 77] = 30.0;
    let hidden = noise(ROWS * RANK, 91, 1.0);
    let before = noise(VOCABULARY * RANK, 92, 1.0);
    let after = noise(VOCABULARY * RANK, 93, 1.0);
    let codebooks = [&before, &after].map(|c| floats(&device, c, RANK));
    let scratch = SelectorScratch::new(&device).unwrap();
    let rows = device.buffer_with(&logits).unwrap();
    let projected = bf16(&device, &hidden);
    let anchor = 1234;
    run(&device, |g| {
        let codebooks = codebooks.each_ref();
        let rows = (&rows, &columns);
        draft_select(g, rows, &projected, codebooks, anchor, &scratch);
    });
    let lattice = scratch.read().unwrap();

    let width = CANDIDATES as usize;
    let mut previous = vec![anchor; width];
    for position in 0..PROPOSED as usize {
        let row = &logits[(position + 1) * row_width..][..row_width];
        let mut best: Vec<usize> = (0..row_width).collect();
        best.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
        best.truncate(width);
        let want: Vec<f32> = best.iter().map(|&column| row[column]).collect();
        let best: Vec<u32> = best.into_iter().map(|column| tokens[column]).collect();
        let tokens = &lattice.tokens[position * width..][..width];
        assert_eq!(tokens, best, "position {position}");
        assert_eq!(lattice.logits[position * width..][..width], want);
        let hidden = &hidden[(position + 1) * RANK..][..RANK];
        let row = |book: &[f32], token: u32| book[token as usize * RANK..][..RANK].to_vec();
        let edges = previous.iter().flat_map(|&p| {
            let p = row(&before, p);
            let (after, best) = (&after, &best);
            best.iter().map(move |&c| {
                let terms = p.iter().zip(hidden).zip(row(after, c));
                terms.map(|((p, h), c)| p * h * c).sum::<f32>()
            })
        });
        let want: Vec<f32> = edges.collect();
        let got = &lattice.edges[position * width * width..][..width * width];
        // The rows before position 0 all stand for the anchor.
        let checked = if position == 0 { width } else { width * width };
        let label = format!("pairs at position {position}");
        assert_close(&label, &got[..checked], &want[..checked], 1e-4, 1e-3);
        previous = best;
    }
}
