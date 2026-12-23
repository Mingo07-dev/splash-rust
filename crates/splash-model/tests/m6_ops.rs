//! The operations' kernels on M6's own weights, against the CPU reference.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-model --release --test m6_ops -- --ignored`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use splash_gguf::{GgufFile, TensorType, dequantize_to_vec};
use splash_metal::{Buffer, CommandGraph, Device, Storage};
use splash_model::float::{bf16_bits, bf16_round, bf16_to_f32};
use splash_model::ops::{
    ArgmaxScratch, HyperMix, HyperOps, HyperScratch, LaneRows, LinearOps, LinearScratch,
    TARGET_PAIRS, Target, argmax, embed_iq4_nl, float_projection, rms_norm, target_rope_tables,
};
use splash_model::qwen4::Dimensions;
use splash_model::qwen4::dimensions::QWEN4_35B;
use splash_model::qwen4::weights::{Floats, HyperWeights, MixerWeights, Planes, WeightLoader};
use splash_model::reference;

/// GPU cores the tile selection assumes: the M1 Max's.
const CORES: u32 = 32;
const STREAMS: usize = 4;
const HIDDEN: usize = 2048;
/// Rounding of a long fp32 sum, relative to the magnitude of its terms.
const SUM_ERROR: f32 = 1e-4;
/// Rounding to bf16, relative to the value: half a step of eight bits.
const BF16_ERROR: f32 = 1.01 / 256.0;

struct M6 {
    device: Device,
    file: GgufFile,
}

impl M6 {
    fn open() -> Self {
        let path = std::env::var("SPLASH_RUST_M6_GGUF").expect("set SPLASH_RUST_M6_GGUF");
        Self {
            device: Device::new().unwrap(),
            file: GgufFile::open(&path).expect("the M6 GGUF opens"),
        }
    }

    fn loader(&self) -> WeightLoader<'_> {
        WeightLoader::new(&self.device, &self.file, &QWEN4_35B)
    }

    /// The stored rows of a tensor `columns` wide.
    fn stored(&self, name: &str, columns: usize, rows: impl Iterator<Item = usize>) -> Vec<f32> {
        let tensor = self.file.tensor(name).expect(name);
        let elements: u64 = tensor.dims.iter().product();
        let row_bytes = tensor.bytes.len() / (elements as usize / columns);
        let native: Vec<u8> = rows
            .flat_map(|r| &tensor.bytes[r * row_bytes..][..row_bytes])
            .copied()
            .collect();
        dequantize_to_vec(tensor.dtype, &native).unwrap()
    }

    fn run(&self, build: impl FnOnce(&mut CommandGraph)) {
        let mut graph = CommandGraph::new();
        build(&mut graph);
        self.device.run(&graph).unwrap();
    }

    fn floats(&self, count: usize) -> Buffer {
        self.device.buffer_with(&vec![f32::NAN; count]).unwrap()
    }

    fn bf16(&self, count: usize) -> Buffer {
        self.device.buffer_with(&vec![0x7FC0u16; count]).unwrap()
    }

    /// `rows` rows through `weights`, in a buffer of whole lanes.
    fn project(&self, weights: &Planes, input: &[f32], rows: u32, dtype: TensorType) -> Vec<f32> {
        let ops = LinearOps { cores: CORES };
        let lanes = rows.next_multiple_of(8) as usize;
        let mut padded = input.to_vec();
        padded.resize(lanes * weights.columns as usize, 0.0);
        let count = lanes * weights.rows as usize;
        let output = if dtype == TensorType::F32 {
            self.floats(count)
        } else {
            self.bf16(count)
        };
        let size = ops.scratch_size(weights, rows).unwrap();
        let scratch = LinearScratch::new(&self.device, size).unwrap();
        let input = self.device.buffer_with(&to_bf16(&padded)).unwrap();
        let target = Target {
            buffer: &output,
            dtype,
        };
        // Twice: the second run needs the counters the first one left.
        for _ in 0..2 {
            self.run(|g| {
                ops.project(g, weights, &input, target, rows, &scratch)
                    .unwrap()
            });
        }
        let mut values = if dtype == TensorType::F32 {
            output.read().unwrap()
        } else {
            read_bf16(&output)
        };
        values.truncate(rows as usize * weights.rows as usize);
        values
    }
}

/// `rows` deterministic rows of bf16 values in about [-scale, scale].
fn sample(rows: usize, columns: usize, scale: f32) -> Vec<f32> {
    (0..rows * columns)
        .map(|i| {
            let step = (i as u64 + 1) * 2_654_435_761 % 2001;
            bf16_round((step as f32 / 1000.0 - 1.0) * scale)
        })
        .collect()
}

fn to_bf16(values: &[f32]) -> Vec<u16> {
    values.iter().map(|&v| bf16_bits(v)).collect()
}

fn read_bf16(buffer: &Buffer) -> Vec<f32> {
    buffer
        .read::<u16>()
        .unwrap()
        .into_iter()
        .map(bf16_to_f32)
        .collect()
}

/// Every value within `relative` of the wanted one, plus `absolute`.
fn assert_close(label: &str, got: &[f32], want: &[f32], relative: f32, absolute: f32) {
    assert_eq!(got.len(), want.len(), "{label}: lengths");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let allowed = w.abs() * relative + absolute;
        assert!(
            (g - w).abs() <= allowed,
            "{label}: value {i} is {g}, wanted {w} ± {allowed}"
        );
    }
}

/// `got`, a projection of `input` to `outputs` values a row, at the outputs
/// `checked`, whose weights are `dense`.
fn assert_projects(
    label: &str,
    got: &[f32],
    input: &[f32],
    dense: &[f32],
    outputs: usize,
    checked: &[usize],
    rounding: f32,
) {
    let columns = dense.len() / checked.len();
    let want = reference::project(input, dense, columns);
    assert_eq!(got.len() / outputs, input.len() / columns, "{label}: rows");
    for (row, want) in want.chunks_exact(checked.len()).enumerate() {
        for (&output, &(value, magnitude)) in checked.iter().zip(want) {
            let g = got[row * outputs + output];
            let allowed = value.abs() * rounding + magnitude * SUM_ERROR;
            assert!(
                (g - value).abs() <= allowed,
                "{label}: row {row}, output {output} is {g}, wanted {value} ± {allowed}"
            );
        }
    }
}

/// Projects 1 to 32 rows through every tile and checks some of the outputs.
fn check_planes(m6: &M6, name: &str, weights: &Planes, stored_row: impl Fn(usize) -> usize) {
    let (outputs, columns) = (weights.rows as usize, weights.columns as usize);
    let checked: Vec<usize> = (0..outputs).step_by((outputs / 300).max(1) | 1).collect();
    let dense = m6.stored(name, columns, checked.iter().map(|&r| stored_row(r)));
    let row_counts: &[u32] = if weights.format.register {
        &[1, 2, 3, 9, 17, 32]
    } else {
        &[1, 2]
    };
    for &rows in row_counts {
        let input = sample(rows as usize, columns, 1.0);
        for (dtype, rounding) in [(TensorType::F32, 0.0), (TensorType::BF16, BF16_ERROR)] {
            let label = format!(
                "{name} ({}), {rows} rows to {}",
                weights.format.name,
                dtype.name()
            );
            let got = m6.project(weights, &input, rows, dtype);
            assert_projects(&label, &got, &input, &dense, outputs, &checked, rounding);
        }
    }
}

/// The stored row the kernels read as row `row`, where value heads of
/// `head_rows` rows start at `from`: 32 heads, two to a key head.
fn regrouped(row: usize, from: usize, head_rows: usize) -> usize {
    if row < from {
        return row;
    }
    let (head, within) = ((row - from) / head_rows, (row - from) % head_rows);
    from + (head % 2 * 16 + head / 2) * head_rows + within
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn the_file_has_the_models_dimensions() {
    let m6 = M6::open();
    let found = Dimensions::from_metadata(&m6.file.header().metadata).unwrap();
    assert_eq!(found, QWEN4_35B);
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn embedding_rows_are_the_stored_rows_in_bf16() {
    let m6 = M6::open();
    let weights = m6.loader().embedding().unwrap();
    let tokens = [0u32, 1, 1234, 100_000, 248_319];
    let output = m6.bf16(tokens.len() * HIDDEN);
    let ids = m6.device.buffer_with(&tokens).unwrap();
    let rows = tokens.len() as u32;
    m6.run(|g| embed_iq4_nl(g, &ids, &weights, &output, rows, QWEN4_35B.vocabulary, 2048));
    let stored = m6.stored(
        "token_embd.weight",
        HIDDEN,
        tokens.iter().map(|&t| t as usize),
    );
    let want: Vec<f32> = stored.into_iter().map(bf16_round).collect();
    assert_eq!(read_bf16(&output), want);
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn gdn_and_ple_projections_match_the_stored_rows() {
    let m6 = M6::open();
    let layer = m6.loader().layer(1).unwrap();
    let MixerWeights::Gdn(gdn) = &layer.mixer else {
        panic!("layer 1 is a GDN layer")
    };
    let fused = "blk.1.attn_qkv_gate.weight";
    check_planes(&m6, fused, &gdn.qkv, |r| regrouped(r, 4096, 128));
    check_planes(&m6, fused, &gdn.gate, |r| 8192 + regrouped(r, 0, 128));
    check_planes(&m6, "blk.1.ssm_beta_alpha.weight", &gdn.beta_alpha, |r| {
        r / 32 * 32 + regrouped(r % 32, 0, 1)
    });
    check_planes(&m6, "blk.1.ssm_out.weight", &gdn.output, |r| r);
    let ple = layer
        .ple
        .as_ref()
        .expect("layer 1 has the n-gram embedding");
    check_planes(&m6, "blk.1.ple_key.weight", &ple.key, |r| r);
    check_planes(&m6, "blk.1.ple_value.weight", &ple.value, |r| r);
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn attention_and_moe_projections_match_the_stored_rows() {
    let m6 = M6::open();
    let layer = m6.loader().layer(3).unwrap();
    let MixerWeights::Attention(attention) = &layer.mixer else {
        panic!("layer 3 is an attention layer")
    };
    check_planes(&m6, "blk.3.attn_q.weight", &attention.query_gate, |r| r);
    check_planes(&m6, "blk.3.attn_k.weight", &attention.key, |r| r);
    check_planes(&m6, "blk.3.attn_output.weight", &attention.output, |r| r);
    check_planes(
        &m6,
        "blk.3.ffn_gate_shexp.weight",
        &layer.moe.shared.gate,
        |r| r,
    );
    check_planes(
        &m6,
        "blk.3.ffn_down_shexp.weight",
        &layer.moe.shared.down,
        |r| r,
    );

    check_floats(&m6, "blk.3.ffn_gate_inp.weight", &layer.moe.router);
    check_floats(&m6, "blk.3.indexer.q_proj.weight", &attention.indexer_query);
}

fn check_floats(m6: &M6, name: &str, weights: &Floats) {
    let (outputs, columns) = (weights.rows as usize, weights.columns as usize);
    let dense = m6.stored(name, columns, 0..outputs);
    let checked: Vec<usize> = (0..outputs).collect();
    for rows in [1, 3, 33] {
        let input = sample(rows, columns, 1.0);
        let output = m6.floats(rows * outputs);
        let bound = m6.device.buffer_with(&to_bf16(&input)).unwrap();
        let target = Target {
            buffer: &output,
            dtype: TensorType::F32,
        };
        m6.run(|g| float_projection(g, weights, &bound, target, rows as u32).unwrap());
        let got: Vec<f32> = output.read().unwrap();
        let label = format!("{name} ({}), {rows} rows", weights.dtype.name());
        assert_projects(&label, &got, &input, &dense, outputs, &checked, 0.0);
    }
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn norms_match_the_reference_at_every_width() {
    let m6 = M6::open();
    let loader = m6.loader();
    let (gdn, attention) = (loader.layer(1).unwrap(), loader.layer(3).unwrap());
    let MixerWeights::Attention(attention) = attention.mixer else {
        panic!("layer 3 is an attention layer")
    };
    let ple = gdn.ple.expect("layer 1 has the n-gram embedding");
    for (name, weight) in [
        ("blk.3.attn_q_norm.weight", &attention.query_norm),
        ("blk.3.attn_k_norm.weight", &attention.key_norm),
        ("blk.3.indexer.q_norm.weight", &attention.indexer_query_norm),
        ("blk.1.ple_norm_key.weight", &ple.key_norm),
    ] {
        let width = weight.columns as usize;
        let dense = m6.stored(name, width, 0..1);
        for rows in [1, 5, 65] {
            let input = sample(rows, width, 3.0);
            let bound = m6.device.buffer_with(&to_bf16(&input)).unwrap();
            let output = m6.bf16(rows * width);
            m6.run(|g| rms_norm(g, &bound, weight, &output, rows as u32));
            let want = reference::rms_norm(&input, &dense);
            assert_close(name, &read_bf16(&output), &want, BF16_ERROR, 1e-6);
        }
    }
}

/// Runs one mix of `rows` rows step by step, each step checked from what the
/// GPU left for it.
fn check_mix(m6: &M6, stem: &str, fused: bool, weights: &HyperWeights, rows: usize) {
    let width = STREAMS * HIDDEN;
    let ops = HyperOps {
        rank: QWEN4_35B.hyper_rank,
        cores: CORES,
    };
    let rank = ops.rank as usize;
    let count = rows as u32;
    let label = |step: &str| format!("{stem}, {rows} rows: {step}");
    let dense = |part: &str, columns, range: std::ops::Range<usize>| {
        m6.stored(&format!("{stem}_{part}.weight"), columns, range)
    };
    let norm = dense("norm", width, 0..1);
    let scratch = HyperScratch::new(&m6.device).unwrap();

    let before: Vec<f32> = sample(rows, width, 2.0)
        .iter()
        .map(|x| x * 1.0001)
        .collect();
    let branch = sample(rows, HIDDEN, 1.0);
    let last: Vec<f32> = (0..rows * STREAMS)
        .map(|i| 0.3 + 0.1 * (i % 7) as f32)
        .collect();
    let streams = m6.device.buffer_with(&before).unwrap();
    let branch_buffer = m6.device.buffer_with(&to_bf16(&branch)).unwrap();
    let branch_weights = m6.device.buffer_with(&last).unwrap();
    let normalized = m6.bf16(rows * width);

    // The combining norm adds the last branch, then normalizes.
    let mix = HyperMix {
        streams: &streams,
        norm: &weights.norm.buffer,
        normalized: &normalized,
        inject: weights.inject.as_ref().map(|f| &f.buffer),
        weights: Some(&branch_weights),
        branch: Some(&branch_buffer),
    };
    m6.run(|g| ops.normalize(g, &mix, &scratch, count).unwrap());
    let combined: Vec<f32> = before
        .chunks_exact(width)
        .zip(branch.as_chunks::<HIDDEN>().0)
        .zip(last.as_chunks::<STREAMS>().0)
        .flat_map(|((x, b), w)| reference::hyper_combine(x, b, w))
        .collect();
    let after: Vec<f32> = streams.read().unwrap();
    assert_close(&label("combined streams"), &after, &combined, 1e-6, 1e-6);
    let want: Vec<f32> = after
        .chunks_exact(width)
        .flat_map(|row| reference::hyper_normalize(row, &norm, STREAMS))
        .collect();
    let values = read_bf16(&normalized);
    assert_close(&label("normalized"), &values, &want, BF16_ERROR, 1e-6);
    if fused {
        let inject = dense("down_inject", width, rank..rank + STREAMS);
        let want: Vec<f32> = want
            .chunks_exact(width)
            .flat_map(|row| reference::hyper_weights(row, &inject, STREAMS))
            .collect();
        let got: Vec<f32> = branch_weights.read().unwrap();
        assert_close(&label("weights"), &got, &want, 1e-4, 1e-5);
    }

    // The separate combine and norm leave the same bits.
    let split = m6.device.buffer_with(&before).unwrap();
    let split_weights = m6.device.buffer_with(&last).unwrap();
    let split_normalized = m6.bf16(rows * width);
    m6.run(|g| {
        ops.combine(g, &split, &branch_buffer, &split_weights, count);
        let mix = HyperMix {
            streams: &split,
            normalized: &split_normalized,
            weights: Some(&split_weights),
            branch: None,
            ..mix
        };
        ops.normalize(g, &mix, &scratch, count).unwrap();
    });
    assert_eq!(
        split.read::<f32>().unwrap(),
        after,
        "{}",
        label("split combine")
    );
    assert_eq!(
        read_bf16(&split_normalized),
        values,
        "{}",
        label("split norm")
    );

    // The low-rank projections have no tile for more rows yet.
    if rows > 32 {
        return;
    }
    let down = m6.project(&weights.down, &values, count, TensorType::BF16);
    let low_buffer = m6.device.buffer_with(&to_bf16(&down)).unwrap();
    m6.run(|g| ops.low(g, &low_buffer, count));
    let low = read_bf16(&low_buffer);
    let want: Vec<f32> = down
        .iter()
        .map(|&x| reference::hyper_low(x, STREAMS))
        .collect();
    assert_close(&label("low"), &low, &want, BF16_ERROR, 1e-6);

    let gate = m6.project(&weights.up, &low, count, TensorType::BF16);
    let gate_buffer = m6.device.buffer_with(&to_bf16(&gate)).unwrap();
    let mixed = m6.bf16(rows * HIDDEN);
    m6.run(|g| ops.mix(g, &normalized, &gate_buffer, &mixed, count));
    let want: Vec<f32> = values
        .chunks_exact(width)
        .zip(gate.chunks_exact(width))
        .flat_map(|(x, g)| reference::hyper_mix(x, g, STREAMS))
        .collect();
    assert_close(&label("mixed"), &read_bf16(&mixed), &want, BF16_ERROR, 1e-5);
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn hyper_connections_match_the_reference_step_by_step() {
    let m6 = M6::open();
    let layer = m6.loader().layer(1).unwrap();
    let head = m6.loader().head().unwrap();
    // More than 32 rows take the norm's two-row groups.
    for rows in [1, 3, 32, 40] {
        check_mix(&m6, "blk.1.hc_attn", true, &layer.mixer_hyper, rows);
        check_mix(&m6, "blk.1.hc_ffn", true, &layer.moe_hyper, rows);
        check_mix(&m6, "output_hc", false, &head.hyper, rows);
    }
    for (name, weights) in [
        ("blk.1.hc_attn_up.weight", &layer.mixer_hyper.up),
        ("blk.1.hc_attn_down_inject.weight", &layer.mixer_hyper.down),
        ("output_hc_down.weight", &head.hyper.down),
    ] {
        check_planes(&m6, name, weights, |r| r);
    }
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn output_logits_match_the_stored_rows() {
    let m6 = M6::open();
    let head = m6.loader().head().unwrap();
    check_planes(&m6, "output.weight", &head.output, |r| r);
}

#[test]
fn streams_start_as_the_embedding_and_average_back() {
    let device = Device::new().unwrap();
    let ops = HyperOps {
        rank: 1,
        cores: CORES,
    };
    let rows = 3;
    let embedding = sample(rows, HIDDEN, 1.0);
    let input = device.buffer_with(&to_bf16(&embedding)).unwrap();
    let streams = device
        .buffer(rows * STREAMS * HIDDEN * 4, Storage::Shared)
        .unwrap();
    let mut graph = CommandGraph::new();
    ops.init(&mut graph, &input, &streams, rows as u32);
    device.run(&graph).unwrap();
    for (row, embedded) in streams
        .read::<f32>()
        .unwrap()
        .as_chunks::<{ STREAMS * HIDDEN }>()
        .0
        .iter()
        .zip(embedding.chunks(HIDDEN))
    {
        assert!(
            row.as_chunks::<HIDDEN>()
                .0
                .iter()
                .all(|stream| stream == embedded)
        );
    }

    let values = sample(rows, STREAMS * HIDDEN, 2.0);
    streams.write(&values).unwrap();
    let mean = device.buffer(rows * HIDDEN * 2, Storage::Shared).unwrap();
    let mut graph = CommandGraph::new();
    ops.stream_mean(&mut graph, &streams, &mean, rows as u32);
    device.run(&graph).unwrap();
    let want: Vec<f32> = values
        .as_chunks::<{ STREAMS * HIDDEN }>()
        .0
        .iter()
        .flat_map(|row| reference::stream_mean(row, STREAMS))
        .collect();
    assert_eq!(read_bf16(&mean), want);
}

#[test]
fn rope_tables_match_the_reference() {
    let device = Device::new().unwrap();
    let frequencies = QWEN4_35B.inverse_frequencies();
    let positions = [0u32, 1, 77, 4095, 30_000];
    let axes: Vec<u32> = positions.iter().flat_map(|&p| [p; 3]).collect();
    let count = positions.len() * TARGET_PAIRS as usize;
    let table = || device.buffer(count * 4, Storage::Shared).unwrap();
    let (cosine, sine) = (table(), table());
    let mut graph = CommandGraph::new();
    target_rope_tables(
        &mut graph,
        &device.buffer_with(&axes).unwrap(),
        &device.buffer_with(&frequencies).unwrap(),
        &cosine,
        &sine,
        positions.len() as u32,
    );
    device.run(&graph).unwrap();
    let (cosines, sines): (Vec<f32>, Vec<f32>) = positions
        .iter()
        .flat_map(|&p| reference::rope(p, &frequencies))
        .unzip();
    assert_close(
        "cosines",
        &cosine.read::<f32>().unwrap(),
        &cosines,
        0.0,
        1e-6,
    );
    assert_close("sines", &sine.read::<f32>().unwrap(), &sines, 0.0, 1e-6);
}

#[test]
fn argmax_takes_the_lowest_of_equal_logits_in_every_lane() {
    let device = Device::new().unwrap();
    let vocabulary = QWEN4_35B.vocabulary as usize;
    let rows = 4;
    let mut logits = sample(rows, vocabulary, 5.0);
    // Ties inside a shard, across shards and at both ends of a row.
    for (row, ties) in [
        vec![70_001, 70_002],
        vec![9, 200_000],
        vec![0, vocabulary - 1],
    ]
    .into_iter()
    .enumerate()
    {
        for index in ties {
            logits[row * vocabulary + index] = 9.0;
        }
    }
    let lanes = [
        LaneRows { first: 0, rows: 1 },
        LaneRows { first: 1, rows: 3 },
    ];
    let tokens = device.buffer(rows * 4, Storage::Shared).unwrap();
    let scratch = ArgmaxScratch::new(&device, rows as u32).unwrap();
    let input = device.buffer_with(&logits).unwrap();
    let mut graph = CommandGraph::new();
    argmax(
        &mut graph,
        &device,
        &input,
        &tokens,
        &lanes,
        QWEN4_35B.vocabulary,
        &scratch,
    )
    .unwrap();
    device.run(&graph).unwrap();
    let want: Vec<u32> = logits
        .chunks_exact(vocabulary)
        .map(reference::argmax)
        .collect();
    assert_eq!(want[..3], [70_001, 9, 0]);
    assert_eq!(tokens.read::<u32>().unwrap(), want);
}
