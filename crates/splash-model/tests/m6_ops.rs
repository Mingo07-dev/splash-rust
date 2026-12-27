//! The operations' kernels on M6's own weights, against the CPU reference.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-model --release --test m6_ops -- --ignored`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::*;
use splash_gguf::TensorType;
use splash_metal::{Buffer, CommandGraph, Device, Storage};
use splash_model::float::bf16_round;
use splash_model::ops::{
    HyperMix, HyperOps, HyperScratch, Input, LinearOps, LinearScratch, PACKED_STRIDE, TARGET_PAIRS,
    Target, embed_iq4_nl, float_projection, rms_norm, target_rope_tables,
};
use splash_model::planes::{Floats, Planes};
use splash_model::qwen4::Dimensions;
use splash_model::qwen4::dimensions::QWEN4_35B;
use splash_model::qwen4::layers::{MixLayer, Residual};
use splash_model::qwen4::weights::{HyperWeights, MixerWeights};
use splash_model::reference;
use splash_model::selection::RowMode;

const STREAMS: usize = 4;

/// Projects 1 to 130 rows through every tile and checks some of the outputs,
/// and that of independent rows none depends on how many there are.
fn check_planes(m6: &M6, name: &str, weights: &Planes, stored_row: impl Fn(usize) -> usize) {
    let (outputs, columns) = (weights.rows as usize, weights.columns as usize);
    let checked: Vec<usize> = (0..outputs).step_by((outputs / 300).max(1) | 1).collect();
    let dense = m6.stored(name, columns, checked.iter().map(|&r| stored_row(r)));
    // The weights as the tile of more than 32 rows decodes them.
    let halves: Vec<f32> = dense.iter().map(|&w| half_round(w)).collect();
    for rows in [1, 2, 3, 9, 17, 32, 33, 64, 130] {
        let dense = if rows > 32 { &halves } else { &dense };
        let input = sample(rows as usize, columns, 1.0);
        for (dtype, rounding) in [(TensorType::F32, 0.0), (TensorType::BF16, BF16_ERROR)] {
            let label = format!(
                "{name} ({}), {rows} rows to {}",
                weights.format.name,
                dtype.name()
            );
            let got = m6.project(&[weights], &input, rows, dtype);
            assert_projects(&label, &got, &input, dense, outputs, &checked, rounding);
            if rows > 32 {
                continue;
            }
            let mode = RowMode::Independent;
            let own = |input: &[f32], rows| {
                m6.project_in(mode, &[weights], input, rows, dtype, weights.rows)
            };
            let got = own(&input, rows);
            let label = format!("{label}, independent");
            assert_projects(&label, &got, &input, dense, outputs, &checked, rounding);
            let last = own(&input[input.len() - columns..], 1);
            assert!(got.ends_with(&last), "{label}: the last row by itself");
        }
    }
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
fn segments_of_one_input_are_written_side_by_side() {
    let m6 = M6::open();
    let layer = m6.loader().layer(1).unwrap();
    let MixerWeights::Gdn(gdn) = &layer.mixer else {
        panic!("layer 1 is a GDN layer")
    };
    let segments = [&gdn.qkv, &gdn.gate, &gdn.beta_alpha];
    for rows in [1, 2, 3, 16, 33, 130] {
        let input = sample(rows as usize, HIDDEN, 1.0);
        let fused = m6.project(&segments, &input, rows, TensorType::F32);
        let apart = segments.map(|s| m6.project(&[s], &input, rows, TensorType::F32));
        let want: Vec<f32> = (0..rows as usize)
            .flat_map(|row| {
                let parts = segments.iter().zip(&apart);
                parts.flat_map(move |(s, values)| {
                    let width = s.rows as usize;
                    &values[row * width..][..width]
                })
            })
            .copied()
            .collect();
        // Other K splits round otherwise.
        assert_close(&format!("{rows} rows"), &fused, &want, 1e-3, 1e-3);
        // The distance between the rows changes no bit.
        let project =
            |mode, stride| m6.project_in(mode, &segments, &input, rows, TensorType::F32, stride);
        let apart = project(RowMode::Shared, PACKED_STRIDE);
        assert!(apart == fused, "{rows} rows, {PACKED_STRIDE} apart");
        let fused = project(RowMode::Independent, segments.iter().map(|s| s.rows).sum());
        assert_close(
            &format!("{rows} independent rows"),
            &fused,
            &want,
            1e-3,
            1e-3,
        );
        let apart = project(RowMode::Independent, PACKED_STRIDE);
        assert!(
            apart == fused,
            "{rows} independent rows, {PACKED_STRIDE} apart"
        );
    }
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn a_scratch_sized_for_closer_rows_is_refused() {
    let m6 = M6::open();
    let layer = m6.loader().layer(1).unwrap();
    let MixerWeights::Gdn(gdn) = &layer.mixer else {
        panic!("layer 1 is a GDN layer")
    };
    let segments = [&gdn.qkv, &gdn.gate, &gdn.beta_alpha];
    let outputs = segments.iter().map(|s| s.rows).sum();
    let rows = 16;
    let ops = LinearOps {
        cores: m6.device.capabilities().gpu_cores,
        mode: RowMode::Shared,
    };
    let input = m6.bf16(rows as usize * HIDDEN);
    let output = m6.bf16(rows as usize * PACKED_STRIDE as usize);
    let target = Target {
        buffer: &output,
        dtype: TensorType::BF16,
        columns: PACKED_STRIDE,
    };
    for (columns, fits) in [(outputs, false), (PACKED_STRIDE, true)] {
        let size = ops.scratch_size(&segments, columns, rows).unwrap();
        let scratch = LinearScratch::new(&m6.device, size).unwrap();
        let mut graph = CommandGraph::new();
        let input = Input::Rows(&input);
        let projected = ops.project(&mut graph, &segments, input, target, rows, &scratch);
        assert_eq!(projected.is_ok(), fits, "sized for {columns} columns");
    }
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
            columns: weights.rows,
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
            let want = reference::rms_norm(&input, &dense, reference::RMS_EPSILON);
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
        cores: m6.device.capabilities().gpu_cores,
    };
    let rank = ops.rank as usize;
    let count = rows as u32;
    let label = |step: &str| format!("{stem}, {rows} rows: {step}");
    let dense = |part: &str, columns, range: std::ops::Range<usize>| {
        m6.stored(&format!("{stem}_{part}.weight"), columns, range)
    };
    let norm = dense("norm", width, 0..1);
    let scratch = HyperScratch::new(&m6.device, count).unwrap();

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

    let down = m6.project(&[&weights.down], &values, count, TensorType::BF16);
    let low_buffer = m6.device.buffer_with(&to_bf16(&down)).unwrap();
    m6.run(|g| ops.low(g, &low_buffer, None, count));
    let low = read_bf16(&low_buffer);
    let want: Vec<f32> = down
        .iter()
        .map(|&x| reference::hyper_low(x, STREAMS))
        .collect();
    assert_close(&label("low"), &low, &want, BF16_ERROR, 1e-6);

    let gate = m6.project(&[&weights.up], &low, count, TensorType::BF16);
    let gate_buffer = m6.device.buffer_with(&to_bf16(&gate)).unwrap();
    let mixed = m6.bf16(rows * HIDDEN);
    m6.run(|g| ops.mix(g, &normalized, &gate_buffer, &mixed, None, count));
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
    // The norm takes one-row groups, then two-row ones, then, over 64 rows,
    // another kernel.
    for rows in [1, 3, 32, 40, 64, 65, 130] {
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

/// A mix's last weights, streams and output, in bits.
#[derive(Debug, PartialEq)]
struct Mixed {
    weights: Vec<f32>,
    streams: Vec<f32>,
    output: Vec<f32>,
}

/// Runs a mix of `rows` rows with its combine. Also projects its output by
/// `next`, from the table the mix filled, against the projection of the rows.
fn mix(m6: &M6, mode: RowMode, weights: &HyperWeights, next: &Planes, rows: usize) -> Mixed {
    let width = STREAMS * HIDDEN;
    let cores = m6.device.capabilities().gpu_cores;
    let layer = MixLayer {
        weights,
        hyper: HyperOps {
            rank: QWEN4_35B.hyper_rank,
            cores,
        },
        linear: LinearOps { cores, mode },
    };
    let held = rows.next_multiple_of(8);
    let last: Vec<f32> = (0..held * STREAMS)
        .map(|i| 0.3 + 0.1 * (i % 7) as f32)
        .collect();
    let residual = Residual {
        streams: m6.device.buffer_with(&sample(held, width, 2.0)).unwrap(),
        weights: m6.device.buffer_with(&last).unwrap(),
        branch: m6
            .device
            .buffer_with(&to_bf16(&sample(held, HIDDEN, 1.0)))
            .unwrap(),
    };
    let count = rows as u32;
    let scratch = MixLayer::scratch(&[layer], &m6.device, count).unwrap();
    let size = layer.linear.scratch_size(&[next], next.rows, count);
    let linear = LinearScratch::new(&m6.device, size.unwrap()).unwrap();
    let table = layer.linear.input_table(&[next], count, &linear).unwrap();
    let output = m6.bf16(held * HIDDEN);
    let projected = [(); 2].map(|()| m6.bf16(held * next.rows as usize));
    m6.run(|g| {
        layer
            .decode(g, count, &residual, true, &output, table, &scratch)
            .unwrap();
        let inputs = [
            Input::tabulated_or(table.is_some(), &output),
            Input::Rows(&output),
        ];
        for (input, projected) in inputs.into_iter().zip(&projected) {
            let target = Target::bf16(projected, next.rows);
            layer
                .linear
                .project(g, &[next], input, target, count, &linear)
                .unwrap();
        }
    });
    let [tabulated, plain] = projected.map(|p| read_bf16(&p)[..rows * next.rows as usize].to_vec());
    assert_eq!(tabulated, plain, "{rows} rows: the next projection's table");
    let first = |buffer: &Buffer, columns: usize| {
        let mut values: Vec<f32> = buffer.read().unwrap();
        values.truncate(rows * columns);
        values
    };
    Mixed {
        weights: first(&residual.weights, STREAMS),
        streams: first(&residual.streams, width),
        output: read_bf16(&output)[..rows * HIDDEN].to_vec(),
    }
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn fused_mixes_agree_with_the_separate_kernels_whatever_their_rows() {
    let m6 = M6::open();
    let layer = m6.loader().layer(1).unwrap();
    let head = m6.loader().head().unwrap();
    let MixerWeights::Gdn(gdn) = &layer.mixer else {
        panic!("layer 1 is a GDN layer")
    };
    for (stem, weights, next) in [
        ("blk.1.hc_attn", &layer.mixer_hyper, &gdn.qkv),
        ("blk.1.hc_ffn", &layer.moe_hyper, &gdn.qkv),
        ("output_hc", &head.hyper, &head.output),
    ] {
        assert!(HyperOps::fuses(weights, 32), "{stem}");
        let all = mix(&m6, RowMode::Independent, weights, next, 32);
        let want = mix(&m6, RowMode::Shared, weights, next, 32);
        assert_eq!(all.streams, want.streams, "{stem}");
        assert_close(stem, &all.weights, &want.weights, 1e-4, 1e-5);
        // The separate kernels round the normalized streams, the low rank and
        // the gates as these do: only the order of the sums differs.
        assert_close(stem, &all.output, &want.output, 3.0 * BF16_ERROR, 1e-3);
        for rows in [1, 2, 3, 8, 9, 17] {
            let some = mix(&m6, RowMode::Independent, weights, next, rows);
            let label = format!("{stem}, {rows} rows");
            assert_eq!(some.weights, all.weights[..rows * STREAMS], "{label}");
            let width = STREAMS * HIDDEN;
            assert_eq!(some.streams, all.streams[..rows * width], "{label}");
            assert_eq!(some.output, all.output[..rows * HIDDEN], "{label}");
        }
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
        cores: device.capabilities().gpu_cores,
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
