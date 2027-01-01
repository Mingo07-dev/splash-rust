//! Muse Glimmer's own weights as the kernels read them, against the CPU
//! reference on the file's stored rows.
//!
//! Run: `SPLASH_RUST_GLIMMER_GGUF=<path> cargo test -p splash-model --release --test glimmer_weights -- --ignored --nocapture --test-threads=1`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::iter::once;

use common::glimmer::{Glimmer, HIDDEN, check_segments, paired};
use common::{read_bf16, stored};
use splash_gguf::TensorType;
use splash_metal::CommandGraph;
use splash_model::float::bf16_round;
use splash_model::glimmer::Dimensions;
use splash_model::glimmer::dimensions::GLIMMER_30B;
use splash_model::glimmer::weights::{EmbeddingWeights, LayerWeights};
use splash_model::ops::{embed_rows, embed_rows_f32};
use splash_model::planes::{Floats, Planes};

/// [`check_segments`] against the rows of tensors that `stored_row` names.
fn check_projection(
    glimmer: &Glimmer,
    name: &str,
    segments: &[&Planes],
    stored_row: impl Fn(usize) -> (&'static str, usize),
) {
    let columns = segments[0].columns as usize;
    check_segments(&glimmer.device, name, segments, |output| {
        let (tensor, row) = stored_row(output);
        stored(glimmer.gguf(), tensor, columns, once(row))
    });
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
    let found = Dimensions::from_metadata(&glimmer.gguf().header().metadata).unwrap();
    assert_eq!(found, GLIMMER_30B);
}

#[test]
#[ignore = "needs a Muse Glimmer GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn embedding_rows_are_the_stored_rows() {
    let glimmer = Glimmer::open();
    let weights = EmbeddingWeights::open(&glimmer.device, &glimmer.file, &GLIMMER_30B).unwrap();
    let ones: Vec<f32> = weights.norm.buffer.read().unwrap();
    assert_eq!(ones, vec![1.0; HIDDEN]);

    let tokens = [0u32, 1, 1234, 100_000, 202_047];
    let count = tokens.len() * HIDDEN;
    let device = &glimmer.device;
    let wide = device.buffer_with(&vec![f32::NAN; count]).unwrap();
    let narrow = device.buffer_with(&vec![0x7FC0u16; count]).unwrap();
    let rows = weights.rows(device, &tokens).unwrap();
    let (places, table) = (&rows.places, &rows.table);
    let mut graph = CommandGraph::new();
    let hidden = GLIMMER_30B.hidden;
    embed_rows_f32(&mut graph, places, table, &wide, table.count, hidden);
    embed_rows(&mut graph, places, table, &narrow, table.count, hidden);
    device.run(&graph).unwrap();
    let rows = tokens.iter().map(|&token| token as usize);
    let want = stored(glimmer.gguf(), "token_embd.weight", HIDDEN, rows);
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
    let norm = stored(glimmer.gguf(), "output_norm.weight", HIDDEN, 0..1);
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
    let names = glimmer.gguf().tensors().iter().map(|t| &t.name);
    let names = names.filter(|name| name.starts_with("blk."));
    let stored: usize = names
        .map(|name| glimmer.gguf().tensor(name).unwrap().bytes.len())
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
            read(norm) == stored(glimmer.gguf(), &name, HIDDEN, 0..1),
            "{name}"
        );
    }
    for (name, norm) in [
        ("attn_q_norm", &layer.attention.query_norm),
        ("attn_k_norm", &layer.attention.key_norm),
    ] {
        let name = format!("blk.{index}.{name}.weight");
        let want = stored(glimmer.gguf(), &name, 1, (0..128).map(paired));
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
