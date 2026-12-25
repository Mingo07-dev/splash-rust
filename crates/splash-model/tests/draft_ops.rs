//! The draft's own kernels on constructed rows, which need no model: its
//! convolutions, its attention over the ring and the block, and its selector,
//! each against the CPU reference.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::{BF16_ERROR, assert_close, read_bf16, relative_error, to_bf16};
use splash_gguf::TensorType;
use splash_metal::{Buffer, CommandGraph, Device};
use splash_model::ops::{
    CANDIDATES, Columns, ConvStage, DRAFT_HEAD, DRAFT_HEADS, DRAFT_KV_HEADS, DRAFT_PAIRS,
    DRAFT_ROWS, DRAFT_WINDOW, DraftAttentionScratch, DraftRing, HeadNorms, PROPOSED, Rotation,
    SELECTOR_RANK, SelectorScratch, draft_attention, draft_context, draft_conv, draft_rope_tables,
    draft_select,
};
use splash_model::qwen4::weights::Floats;
use splash_model::reference::{AttentionHistory, DraftConv, DraftLayer};

const ROWS: usize = DRAFT_ROWS as usize;
const HIDDEN: usize = 2048;
const HEAD: usize = DRAFT_HEAD as usize;
const QUERIES: usize = DRAFT_HEADS as usize * HEAD;
/// Keys and values of a row.
const KEY_VALUES: usize = 2 * DRAFT_KV_HEADS as usize * HEAD;

fn run(device: &Device, build: impl FnOnce(&mut CommandGraph)) {
    let mut graph = CommandGraph::new();
    build(&mut graph);
    device.run(&graph).unwrap();
}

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

/// Values of no regular pattern in about [-scale, scale].
fn noise(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed;
    let value = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        ((state >> 40) as f32 / (1u32 << 23) as f32 - 1.0) * scale
    };
    let values: Vec<f32> = std::iter::repeat_with(value).take(count).collect();
    read_back(&values)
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

/// A layer that only its head norms and its ring's rows make.
fn attention_layer() -> DraftLayer {
    let none = || DraftConv {
        base: Vec::new(),
        kernel: Vec::new(),
    };
    DraftLayer {
        attention_norm: vec![1.0; HIDDEN],
        attention_conv: none(),
        query: Vec::new(),
        key_value: vec![0.0; KEY_VALUES * HIDDEN],
        query_norm: noise(HEAD, 5, 0.4).iter().map(|x| x + 1.0).collect(),
        key_norm: noise(HEAD, 6, 0.4).iter().map(|x| x + 1.0).collect(),
        output: Vec::new(),
        mlp_norm: Vec::new(),
        mlp_conv: none(),
        gate: Vec::new(),
        up: Vec::new(),
        down: Vec::new(),
    }
}

fn frequencies() -> Vec<f32> {
    let pairs = DRAFT_PAIRS as f32;
    (0..DRAFT_PAIRS)
        .map(|pair| 1e7f32.powf(-(pair as f32) / pairs))
        .collect()
}

/// The context goes into the ring in uneven parts, and a block after each is
/// checked: the ring part empty, full, and past its end.
#[test]
fn a_block_attends_the_last_window_and_its_rows_before() {
    let device = Device::new().unwrap();
    let mut layer = attention_layer();
    layer.query_norm = read_back(&layer.query_norm);
    layer.key_norm = read_back(&layer.key_norm);
    let norms = [&layer.query_norm, &layer.key_norm].map(|n| floats(&device, n, HEAD));
    let frequencies = frequencies();
    let inverse = device.buffer_with(&frequencies).unwrap();
    let tables = |graph: &mut CommandGraph, start: u32, rows: u32| {
        let positions: Vec<u32> = (start..start + rows).collect();
        let positions = device.buffer_with(&positions).unwrap();
        let table = vec![f32::NAN; (rows * DRAFT_PAIRS) as usize];
        let [cosine, sine] = [0, 1].map(|_| device.buffer_with(&table).unwrap());
        draft_rope_tables(graph, &positions, &inverse, &cosine, &sine, rows);
        [cosine, sine]
    };
    let ring = DraftRing::new(&device).unwrap();
    let scratch = DraftAttentionScratch::new(&device).unwrap();
    let mut history = AttentionHistory::default();
    let mut length = 0;
    for (part, rows) in [0, 1, 7, 1500, 540, 3, 2048, 8].into_iter().enumerate() {
        let context = noise(rows as usize * KEY_VALUES, 7 + part as u64, 1.0);
        let packed = noise(ROWS * (QUERIES + KEY_VALUES), 70 + part as u64, 1.0);
        for row in context.as_chunks::<KEY_VALUES>().0 {
            layer.push(&mut history, row, &frequencies);
        }
        run(&device, |g| {
            if rows > 0 {
                let [cosine, sine] = &tables(g, length, rows);
                let packed = bf16(&device, &context);
                let rotation = Rotation { cosine, sine };
                draft_context(g, &packed, &norms[1], rotation, &ring, length, rows);
            }
            length += rows;
            let [cosine, sine] = &tables(g, length, DRAFT_ROWS);
            let (rotation, [query, key]) = (Rotation { cosine, sine }, &norms);
            let norms = HeadNorms { query, key };
            let packed = bf16(&device, &packed);
            draft_attention(g, &packed, norms, rotation, &ring, length, &scratch);
        });
        let got = &read_bf16(&scratch.queries)[..ROWS * QUERIES];
        let rows = packed.chunks(QUERIES + KEY_VALUES);
        let (queries, key_values): (Vec<_>, Vec<_>) = rows.map(|r| r.split_at(QUERIES)).unzip();
        let window = DRAFT_WINDOW as usize;
        let (queries, key_values) = (queries.concat(), key_values.concat());
        let want = layer.attend(&history, &queries, &key_values, &frequencies, window);
        let error = relative_error(got, &want, HEAD);
        println!("after {length} tokens: off by {error:.1e}");
        assert!(error < 0.01, "after {length} tokens: off by {error}");
    }
}

#[test]
fn candidates_are_the_best_logits_and_their_pairs_scored() {
    candidates_of(Columns::all(5000));
}

#[test]
fn candidates_of_a_part_of_the_vocabulary_keep_their_tokens() {
    candidates_of(Columns {
        leading: 3000,
        trailing: 4200,
        count: 3800,
    });
}

/// Checks the candidates by logits of these `columns` of 5000 tokens.
fn candidates_of(columns: Columns) {
    const VOCABULARY: usize = 5000;
    const RANK: usize = SELECTOR_RANK as usize;
    let device = Device::new().unwrap();
    let row_width = columns.count as usize;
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
        let rows = (&rows, columns);
        draft_select(g, rows, &projected, codebooks, anchor, &scratch);
    });
    let lattice = scratch.read().unwrap();

    let token_of = |column: usize| match column as u32 {
        column if column < columns.leading => column,
        column => column - columns.leading + columns.trailing,
    };
    let width = CANDIDATES as usize;
    let mut previous = vec![anchor; width];
    for position in 0..PROPOSED as usize {
        let row = &logits[(position + 1) * row_width..][..row_width];
        let mut best: Vec<usize> = (0..row_width).collect();
        best.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
        best.truncate(width);
        let want: Vec<f32> = best.iter().map(|&column| row[column]).collect();
        let best: Vec<u32> = best.into_iter().map(token_of).collect();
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
