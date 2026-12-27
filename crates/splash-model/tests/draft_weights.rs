//! The draft's weights in the GPU's tiles, against their rounding on the CPU.
//!
//! Run: `SPLASH_RUST_DRAFT=<folder> SPLASH_RUST_M6_GGUF=<path> cargo test
//! -p splash-model --release --test draft_weights -- --ignored`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::path::PathBuf;

use common::*;
use splash_gguf::TensorType;
use splash_model::affine::{dequantize_affine4, quantize_affine4};
use splash_model::draft::DraftDimensions;
use splash_model::draft::weights::DraftWeights;
use splash_model::float::bf16_to_f32;
use splash_model::qwen4::dimensions::QWEN4_35B;
use splash_model::qwen4::weights::Planes;
use splash_model::safetensors::SafetensorsFile;

/// Projects 1 to 33 rows through the tiles and checks some of the outputs.
fn check_planes(m6: &M6, file: &SafetensorsFile, stems: &[(&str, usize)], planes: &Planes) {
    let (outputs, columns) = (planes.rows as usize, planes.columns as usize);
    let stored: Vec<u8> = stems
        .iter()
        .flat_map(|&(stem, rows)| {
            let tensor = file.tensor(&format!("{stem}.weight"), &[rows, columns]);
            tensor.unwrap().bytes
        })
        .copied()
        .collect();
    let checked: Vec<usize> = (0..outputs).step_by((outputs / 300).max(1) | 1).collect();
    let row_bytes = 2 * columns;
    let dense: Vec<f32> = checked
        .iter()
        .flat_map(|row| {
            let row = &stored[row * row_bytes..][..row_bytes];
            dequantize_affine4(&quantize_affine4(row).unwrap())
        })
        .collect();
    let halves: Vec<f32> = dense.iter().map(|&w| half_round(w)).collect();
    for rows in [1, 2, 3, 8, 16, 32, 33, 130] {
        let dense = if rows > 32 { &halves } else { &dense };
        let input = sample(rows as usize, columns, 1.0);
        for (dtype, rounding) in [(TensorType::F32, 0.0), (TensorType::BF16, BF16_ERROR)] {
            let label = format!("{stems:?}, {rows} rows to {}", dtype.name());
            let got = m6.project(&[planes], &input, rows, dtype);
            assert_projects(&label, &got, &input, dense, outputs, &checked, rounding);
        }
    }
}

#[test]
#[ignore = "needs the draft (SPLASH_RUST_DRAFT) and the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn projections_are_the_rounded_weights_and_floats_the_stored_ones() {
    let m6 = M6::open();
    let folder = PathBuf::from(std::env::var("SPLASH_RUST_DRAFT").expect("set SPLASH_RUST_DRAFT"));
    let dims = DraftDimensions::read(&folder, QWEN4_35B.sizes()).unwrap();
    let start = std::time::Instant::now();
    let weights = DraftWeights::load(&m6.device, &folder, &dims).unwrap();
    println!("loaded in {:.2?}", start.elapsed());
    let file = SafetensorsFile::open(folder.join("model.safetensors")).unwrap();
    let check = |stems: &[(&str, usize)], planes| check_planes(&m6, &file, stems, planes);

    check(&[("fc", 2048)], &weights.context);
    let selector = &weights.selector;
    check(
        &[("candidate_selector.hidden_projection", 256)],
        &selector.hidden,
    );
    assert_eq!(weights.layers.len(), 5);
    for (n, layer) in weights.layers.iter().enumerate() {
        let name = |part: &str| format!("layers.{n}.{part}");
        let attention = ["q", "k", "v", "o"].map(|p| name(&format!("self_attn.{p}_proj")));
        let [q, k, v, o] = attention.each_ref().map(String::as_str);
        check(&[(q, 2048), (k, 256), (v, 256)], &layer.qkv);
        check(&[(o, 2048)], &layer.output);
        check(
            &[(&name("attention_conv.kernel_projection"), 512)],
            &layer.attention_conv.kernel,
        );
        check(
            &[(&name("mlp_conv.kernel_projection"), 512)],
            &layer.mlp_conv.kernel,
        );
        check(&[(&name("mlp.gate_proj"), 6144)], &layer.mlp.gate);
        check(&[(&name("mlp.up_proj"), 6144)], &layer.mlp.up);
        check(&[(&name("mlp.down_proj"), 2048)], &layer.mlp.down);
    }

    let codebook = "candidate_selector.successor_codebook";
    let stored = file.tensor(codebook, &[248_320, 256]).unwrap();
    let loaded = &selector.successor;
    assert_eq!((loaded.rows, loaded.columns), (248_320, 256));
    let want = stored.bytes.as_chunks::<2>().0;
    let want = want.iter().map(|&b| bf16_to_f32(u16::from_le_bytes(b)));
    assert!(read_bf16(&loaded.buffer).into_iter().eq(want));
}
