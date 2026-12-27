//! Muse Glimmer's own weights as the kernels read them, against the CPU
//! reference on the file's stored rows.
//!
//! Run: `SPLASH_RUST_GLIMMER_GGUF=<path> cargo test -p splash-model --release --test glimmer_weights -- --ignored --nocapture --test-threads=1`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::iter::once;

use common::{BF16_ERROR, SUM_ERROR, half_round, project, read_bf16, sample, stored};
use splash_gguf::{GgufFile, TensorType};
use splash_metal::{CommandGraph, Device};
use splash_model::float::bf16_round;
use splash_model::glimmer::Dimensions;
use splash_model::glimmer::dimensions::GLIMMER_30B;
use splash_model::glimmer::weights::{LayerWeights, WeightLoader};
use splash_model::ops::{embed_q4_k, embed_q4_k_f32};
use splash_model::planes::{Floats, Planes};
use splash_model::reference;
use splash_model::selection::RowMode;

const HIDDEN: usize = 6656;

struct Glimmer {
    device: Device,
    file: GgufFile,
}

impl Glimmer {
    fn open() -> Self {
        let path = std::env::var("SPLASH_RUST_GLIMMER_GGUF").expect("set SPLASH_RUST_GLIMMER_GGUF");
        Self {
            device: Device::new().unwrap(),
            file: GgufFile::open(&path).expect("the Glimmer GGUF opens"),
        }
    }

    fn loader(&self) -> WeightLoader<'_> {
        WeightLoader::new(&self.device, &self.file, &GLIMMER_30B)
    }
}

/// The stored row the kernels read as row `row` of heads of 128 rows: each
/// pair's first, then the seconds.
fn paired(row: usize) -> usize {
    let (head, within) = (row / 128, row % 128);
    head * 128 + within / 64 + within % 64 * 2
}

/// Checks the projection by `segments` of up to 100 rows, plain and gated, at
/// some of its outputs, each the row of a tensor that `stored_row` names.
/// Also that a row of a decode step does not depend on the others.
fn check_projection(
    glimmer: &Glimmer,
    name: &str,
    segments: &[&Planes],
    stored_row: impl Fn(usize) -> (&'static str, usize),
) {
    let outputs: usize = segments.iter().map(|s| s.rows as usize).sum();
    let columns = segments[0].columns as usize;
    let checked: Vec<usize> = (0..outputs).step_by((outputs / 300).max(1) | 1).collect();
    let row_of = |&output: &usize| {
        let (tensor, row) = stored_row(output);
        stored(&glimmer.file, tensor, columns, once(row))
    };
    let dense: Vec<f32> = checked.iter().flat_map(row_of).collect();
    let input = sample(100, columns, 1.0);
    let gates = sample(100, outputs, 4.0);
    let want = reference::project(&input[..32 * columns], &dense, columns);
    // The tile of more than 32 rows decodes the weights to half.
    let halves: Vec<f32> = dense.iter().map(|&w| half_round(w)).collect();
    let want_halves = reference::project(&input, &halves, columns);

    for (dtype, gated) in [
        (TensorType::F32, false),
        (TensorType::BF16, false),
        (TensorType::BF16, true),
    ] {
        let kind = format!(
            "{name} to {}{}",
            dtype.name(),
            ["", " gated"][gated as usize]
        );
        let run = |first: usize, rows: usize| {
            let input = &input[first * columns..][..rows * columns];
            let gates = gated.then(|| &gates[first * outputs..][..rows * outputs]);
            let mode = RowMode::Independent;
            let (device, stride) = (&glimmer.device, outputs as u32);
            project(
                device,
                mode,
                segments,
                input,
                gates,
                rows as u32,
                dtype,
                stride,
            )
        };
        for rows in [1, 8, 32, 64, 100] {
            let got = run(0, rows);
            let want = if rows > 32 { &want_halves } else { &want };
            // The error nearest its bound, and that bound.
            let mut worst = (0.0f32, 1.0f32);
            for (row, want) in want.chunks_exact(checked.len()).take(rows).enumerate() {
                for (&output, &(value, magnitude)) in checked.iter().zip(want) {
                    let at = row * outputs + output;
                    let sum = magnitude * SUM_ERROR;
                    let (value, allowed) = match (dtype, gated) {
                        (TensorType::F32, _) => (value, sum),
                        (_, false) => (value, value.abs() * BF16_ERROR + sum),
                        (_, true) => {
                            // Rounded before the gate and after it.
                            let silu = gates[at] / (1.0 + (-gates[at]).exp());
                            let before = value.abs() * BF16_ERROR + sum;
                            let after = (value.abs() + before) * BF16_ERROR;
                            (value * silu, silu.abs() * (before + after))
                        }
                    };
                    let error = (got[at] - value).abs();
                    assert!(
                        error <= allowed,
                        "{kind}, {rows} rows: row {row}, output {output} is {}, wanted {value} ± {allowed}",
                        got[at]
                    );
                    if error * worst.1 > worst.0 * allowed {
                        worst = (error, allowed);
                    }
                }
            }
            let (error, allowed) = worst;
            println!(
                "{kind}, {rows} rows: at most {:.1e} of the bound ({error:.2e} of {allowed:.2e})",
                error / allowed
            );
            if (2..=32).contains(&rows) {
                let alone = run(rows - 1, 1);
                assert!(got.ends_with(&alone), "{kind}: row {rows} by itself");
            }
        }
    }
}

/// The outputs of the attention's joint projection: each head's queries and
/// gate, the keys, the values.
fn attention_row(output: usize) -> (&'static str, usize) {
    match output {
        0..8192 => {
            let (head, within) = (output / 256, output % 256);
            if within < 128 {
                ("blk.0.attn_q.weight", paired(head * 128 + within))
            } else {
                ("blk.0.attn_gate.weight", head * 128 + within - 128)
            }
        }
        8192..8448 => ("blk.0.attn_k.weight", paired(output - 8192)),
        _ => ("blk.0.attn_v.weight", output - 8448),
    }
}

#[test]
#[ignore = "needs a Muse Glimmer GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn the_file_has_the_models_dimensions() {
    let glimmer = Glimmer::open();
    let found = Dimensions::from_metadata(&glimmer.file.header().metadata).unwrap();
    assert_eq!(found, GLIMMER_30B);
}

#[test]
#[ignore = "needs a Muse Glimmer GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn embedding_rows_are_the_stored_rows() {
    let glimmer = Glimmer::open();
    let weights = glimmer.loader().embedding().unwrap();
    let ones: Vec<f32> = weights.norm.buffer.read().unwrap();
    assert_eq!(ones, vec![1.0; HIDDEN]);

    let tokens = [0u32, 1, 1234, 100_000, 202_047];
    let count = tokens.len() * HIDDEN;
    let device = &glimmer.device;
    let ids = device.buffer_with(&tokens).unwrap();
    let wide = device.buffer_with(&vec![f32::NAN; count]).unwrap();
    let narrow = device.buffer_with(&vec![0x7FC0u16; count]).unwrap();
    let (rows, vocabulary) = (tokens.len() as u32, GLIMMER_30B.vocabulary);
    let mut graph = CommandGraph::new();
    let (table, hidden) = (&weights.tokens, GLIMMER_30B.hidden);
    embed_q4_k_f32(&mut graph, &ids, table, &wide, rows, vocabulary, hidden);
    embed_q4_k(&mut graph, &ids, table, &narrow, rows, vocabulary, hidden);
    device.run(&graph).unwrap();
    let rows = tokens.iter().map(|&token| token as usize);
    let want = stored(&glimmer.file, "token_embd.weight", HIDDEN, rows);
    assert!(wide.read::<f32>().unwrap() == want, "fp32 rows");
    let want: Vec<f32> = want.into_iter().map(bf16_round).collect();
    assert!(read_bf16(&narrow) == want, "bf16 rows");
}

#[test]
#[ignore = "needs a Muse Glimmer GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn layer_projections_match_the_stored_rows() {
    let glimmer = Glimmer::open();
    let layer = glimmer.loader().layer(0).unwrap();
    let (attention, mlp) = (&layer.attention, &layer.mlp);
    let joint = [&attention.query_gate, &attention.key, &attention.value];
    check_projection(&glimmer, "qkv", &joint, attention_row);
    let check = |name, weights: &Planes, tensor| {
        check_projection(&glimmer, name, &[weights], |row| (tensor, row));
    };
    check("output", &attention.output, "blk.0.attn_output.weight");
    check("gate", &mlp.gate, "blk.0.ffn_gate.weight");
    check("up", &mlp.up, "blk.0.ffn_up.weight");
    check("down", &mlp.down, "blk.0.ffn_down.weight");
}

#[test]
#[ignore = "needs a Muse Glimmer GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn the_head_matches_the_stored_rows_and_scales_its_norm() {
    let glimmer = Glimmer::open();
    let head = glimmer.loader().head().unwrap();
    let norm = stored(&glimmer.file, "output_norm.weight", HIDDEN, 0..1);
    let want: Vec<f32> = norm
        .iter()
        .map(|&w| (f64::from(w) / 26f64.sqrt()) as f32)
        .collect();
    common::assert_close("final norm", &read(&head.norm), &want, 1e-7, 0.0);
    check_projection(&glimmer, "head", &[&head.output], |row| {
        ("output.weight", row)
    });
}

fn read(floats: &Floats) -> Vec<f32> {
    assert_eq!((floats.dtype, floats.rows), (TensorType::F32, 1));
    floats.buffer.read().unwrap()
}

/// Every layer's tensors are there, of the types and sizes the kernels take,
/// and fill as many bytes as in the file.
#[test]
#[ignore = "needs a Muse Glimmer GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn every_layer_loads() {
    let glimmer = Glimmer::open();
    let mut loaded = 0;
    for index in 0..GLIMMER_30B.layers {
        let layer = glimmer.loader().layer(index).unwrap();
        check_norms(&glimmer, index, &layer);
        loaded += bytes(&layer);
    }
    let names = glimmer.file.tensors().iter().map(|t| &t.name);
    let names = names.filter(|name| name.starts_with("blk."));
    let stored: usize = names
        .map(|name| glimmer.file.tensor(name).unwrap().bytes.len())
        .sum();
    assert_eq!(loaded, stored);
}

fn check_norms(glimmer: &Glimmer, index: u32, layer: &LayerWeights) {
    for (name, norm) in [
        ("attn_norm", &layer.attention_norm),
        ("post_attention_norm", &layer.attention_post_norm),
        ("ffn_norm", &layer.mlp_norm),
        ("post_ffw_norm", &layer.mlp_post_norm),
    ] {
        let name = format!("blk.{index}.{name}.weight");
        assert!(
            read(norm) == stored(&glimmer.file, &name, HIDDEN, 0..1),
            "{name}"
        );
    }
    for (name, norm) in [
        ("attn_q_norm", &layer.attention.query_norm),
        ("attn_k_norm", &layer.attention.key_norm),
    ] {
        let name = format!("blk.{index}.{name}.weight");
        let want = stored(&glimmer.file, &name, 1, (0..128).map(paired));
        assert_eq!(read(norm), want, "{name}");
    }
}

fn bytes(layer: &LayerWeights) -> usize {
    let LayerWeights { attention, mlp, .. } = layer;
    let planes = [
        &attention.query_gate,
        &attention.key,
        &attention.value,
        &attention.output,
        &mlp.gate,
        &mlp.up,
        &mlp.down,
    ];
    let norms = [
        &layer.attention_norm,
        &attention.query_norm,
        &attention.key_norm,
        &layer.attention_post_norm,
        &layer.mlp_norm,
        &layer.mlp_post_norm,
    ];
    let planes = planes.iter().map(|p| p.plane0.len() + p.meta.len());
    planes.sum::<usize>() + norms.iter().map(|n| n.buffer.len()).sum::<usize>()
}
