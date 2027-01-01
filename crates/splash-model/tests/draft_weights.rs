//! A draft's weights in the GPU's tiles, against those of its file on the CPU:
//! M6's, stored in bf16, and Muse Glimmer's, most of them packed or in NVFP4.
//!
//! Run: `SPLASH_RUST_DRAFT=<folder> SPLASH_RUST_GLIMMER_DRAFT=<folder> cargo test
//! -p splash-model --release --test draft_weights -- --ignored --nocapture`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::path::PathBuf;

use common::nvfp4::nvfp4_row;
use common::*;
use splash_gguf::{TensorType, dequantize_to_vec};
use splash_metal::Device;
use splash_model::affine::{dequantize_affine4, quantize_affine4};
use splash_model::draft::DraftDimensions;
use splash_model::draft::dimensions::StoredProjections;
use splash_model::draft::weights::{ConvWeights, DraftWeights};
use splash_model::float::{bf16_to_f32, f16_to_f32};
use splash_model::fractional::{FRACTIONAL_GROUP, FractionalWeights, q4_k_blocks};
use splash_model::glimmer::dimensions::GLIMMER_30B;
use splash_model::ops::CONV_STAGES;
use splash_model::planes::{Floats, Planes};
use splash_model::qwen4::dimensions::QWEN4_35B;
use splash_model::safetensors::Safetensors;
use splash_model::selection::RowMode;
use splash_model::target::TargetSizes;

/// A tensor's rows on the CPU, as the kernels are to multiply them.
struct Rows<'a> {
    file: &'a Safetensors,
    stem: &'a str,
    rows: usize,
    columns: usize,
    stored: StoredProjections,
}

impl Rows<'_> {
    fn row(&self, row: usize) -> Vec<f32> {
        match self.stored {
            StoredProjections::Bf16 => {
                let stored = self.part("", self.columns, 2, row);
                dequantize_affine4(&quantize_affine4(stored).unwrap())
            }
            StoredProjections::FractionalQ4 => self.packed_row(row),
            StoredProjections::Nvfp4 => {
                nvfp4_row(self.file, self.stem, [self.rows, self.columns], row)
            }
        }
    }

    /// The row as Q4_K blocks, which must be the stored one but for what a block
    /// rounds its offset by.
    fn packed_row(&self, row: usize) -> Vec<f32> {
        let groups = self.columns / FRACTIONAL_GROUP;
        let codes = self.part("_packed", self.columns / 2, 1, row);
        let scales = self.part("_scale", groups, 2, row);
        let offsets = self.part("_offset", groups, 2, row);
        let blocks = q4_k_blocks(FractionalWeights {
            codes,
            scales,
            offsets,
        });
        let weights = dequantize_to_vec(TensorType::Q4_K, &blocks.unwrap()).unwrap();
        for (i, &weight) in weights.iter().enumerate() {
            let code = codes[i / 2] >> (4 * (i % 2)) & 15;
            let [scale, offset] = [scales, offsets].map(|halves| {
                let bits = halves.as_chunks().0[i / FRACTIONAL_GROUP];
                f64::from(f16_to_f32(u16::from_le_bytes(bits)))
            });
            let want = (f64::from(code) + offset) * scale;
            let kept = (offset * scale).abs() * 2f64.powi(-12);
            let summed = (15.0 + offset.abs()) * scale.abs() * 2f64.powi(-23);
            let error = (f64::from(weight) - want).abs();
            assert!(error <= kept + summed, "{} {row}, {i}: {error}", self.stem);
        }
        weights
    }

    /// The bytes of a row of the tensor whose name ends so.
    fn part(&self, suffix: &str, columns: usize, bytes: usize, row: usize) -> &[u8] {
        let name = format!("{}.weight{suffix}", self.stem);
        let tensor = self.file.tensor(&name, &[self.rows, columns]).unwrap();
        &tensor.bytes[row * columns * bytes..][..columns * bytes]
    }
}

struct Checked<'a> {
    device: &'a Device,
    file: &'a Safetensors,
}

impl Checked<'_> {
    /// Projects 1 to 130 rows through `planes`, which hold the tensors `stems`,
    /// named with their rows, and checks some of the outputs.
    fn planes(&self, stored: StoredProjections, stems: &[(&str, u32)], planes: &Planes) {
        let (outputs, columns) = (planes.rows as usize, planes.columns as usize);
        let parts = stems.iter().map(|&(stem, rows)| Rows {
            file: self.file,
            stem,
            rows: rows as usize,
            columns,
            stored,
        });
        let rows: Vec<_> = parts
            .flat_map(|part| (0..part.rows).map(move |row| (part.stem, part.rows, row)))
            .collect();
        assert_eq!(rows.len(), outputs, "{stems:?}");
        let checked: Vec<usize> = (0..outputs).step_by((outputs / 300).max(1) | 1).collect();
        let dense: Vec<f32> = checked
            .iter()
            .flat_map(|&output| {
                let (stem, rows, row) = rows[output];
                let part = Rows {
                    file: self.file,
                    stem,
                    rows,
                    columns,
                    stored,
                };
                part.row(row)
            })
            .collect();
        // The tile of more than 32 rows decodes the weights to half.
        let halves: Vec<f32> = dense.iter().map(|&w| half_round(w)).collect();
        for rows in [1, 2, 3, 8, 16, 32, 33, 130] {
            let dense = if rows > 32 { &halves } else { &dense };
            let input = sample(rows as usize, columns, 1.0);
            for (dtype, rounding) in [(TensorType::F32, 0.0), (TensorType::BF16, BF16_ERROR)] {
                let label = format!("{stems:?}, {rows} rows to {}", dtype.name());
                let (mode, stride) = (RowMode::Shared, planes.rows);
                let device = self.device;
                let got = project(device, mode, &[planes], &input, None, rows, dtype, stride);
                assert_projects(&label, &got, &input, dense, outputs, &checked, rounding);
            }
        }
    }

    fn floats(&self, name: &str, shape: &[usize], loaded: &Floats) {
        let (&columns, outer) = shape.split_last().unwrap();
        let sizes = (loaded.rows as usize, loaded.columns as usize);
        assert_eq!(sizes, (outer.iter().product(), columns), "{name}");
        let stored = self.file.tensor(name, shape).unwrap().bytes.as_chunks().0;
        let stored = stored.iter().map(|&b| bf16_to_f32(u16::from_le_bytes(b)));
        assert!(read_bf16(&loaded.buffer).into_iter().eq(stored), "{name}");
    }
}

/// Every weight of the draft in the folder that `variable` names.
fn check_draft(variable: &str, target: TargetSizes) {
    let folder = std::env::var(variable).unwrap_or_else(|_| panic!("set {variable}"));
    let folder = PathBuf::from(folder);
    let dims = DraftDimensions::read(&folder, target).unwrap();
    let device = &Device::new().unwrap();
    let start = std::time::Instant::now();
    let weights = DraftWeights::load(device, &folder, &dims).unwrap();
    println!("loaded in {:.2?}", start.elapsed());
    let file = &Safetensors::open(&folder).unwrap();
    let checked = Checked { device, file };
    let projection =
        |stems: &[(&str, u32)], planes| checked.planes(dims.projections, stems, planes);
    let rounded = |stem: &str, rows, planes| {
        checked.planes(StoredProjections::Bf16, &[(stem, rows)], planes);
    };

    let hidden = dims.hidden as usize;
    let selector = &weights.selector;
    projection(&[("fc", dims.hidden)], &weights.context);
    checked.floats("hidden_norm.weight", &[hidden], &weights.context_norm);
    checked.floats("norm.weight", &[hidden], &weights.norm);
    let stem = "candidate_selector.hidden_projection";
    rounded(stem, dims.selector_rank, &selector.hidden);
    let codebook = [dims.vocabulary as usize, dims.selector_rank as usize];
    for (name, loaded) in [
        ("predecessor", &selector.predecessor),
        ("successor", &selector.successor),
    ] {
        let name = format!("candidate_selector.{name}_codebook");
        checked.floats(&name, &codebook, loaded);
    }

    assert_eq!(weights.layers.len(), dims.layers as usize);
    let (queries, values) = (dims.heads * dims.head, dims.kv_heads * dims.head);
    for (n, layer) in weights.layers.iter().enumerate() {
        let name = |part: &str| format!("layers.{n}.{part}");
        let [q, k, v] = ["q", "k", "v"].map(|p| name(&format!("self_attn.{p}_proj")));
        projection(&[(&q, queries), (&k, values), (&v, values)], &layer.qkv);
        let output = name("self_attn.o_proj");
        projection(&[(&output, dims.hidden)], &layer.output);
        projection(&[(&name("mlp.gate_proj"), dims.mlp_width)], &layer.mlp.gate);
        projection(&[(&name("mlp.up_proj"), dims.mlp_width)], &layer.mlp.up);
        projection(&[(&name("mlp.down_proj"), dims.hidden)], &layer.mlp.down);
        for (part, conv) in [
            ("attention_conv", &layer.attention_conv),
            ("mlp_conv", &layer.mlp_conv),
        ] {
            let ConvWeights { base, kernel } = conv;
            let (stages, taps) = (CONV_STAGES, dims.conv_taps);
            let added = stages * taps * (dims.hidden / dims.conv_group);
            rounded(&name(&format!("{part}.kernel_projection")), added, kernel);
            let shape = [stages as usize, taps as usize, hidden];
            checked.floats(&name(&format!("{part}.base_kernel")), &shape, base);
        }
        let head = dims.head as usize;
        for (part, width, norm) in [
            ("input_layernorm", hidden, &layer.attention_norm),
            ("post_attention_layernorm", hidden, &layer.mlp_norm),
            ("self_attn.q_norm", head, &layer.query_norm),
            ("self_attn.k_norm", head, &layer.key_norm),
        ] {
            checked.floats(&name(&format!("{part}.weight")), &[width], norm);
        }
        println!("layer {n} checked after {:.0?}", start.elapsed());
    }
}

#[test]
#[ignore = "needs M6's draft (SPLASH_RUST_DRAFT)"]
fn projections_are_the_rounded_weights_and_floats_the_stored_ones() {
    check_draft("SPLASH_RUST_DRAFT", QWEN4_35B.sizes());
}

#[test]
#[ignore = "needs Muse Glimmer's draft (SPLASH_RUST_GLIMMER_DRAFT)"]
fn packed_projections_are_the_stored_weights() {
    check_draft("SPLASH_RUST_GLIMMER_DRAFT", GLIMMER_30B.sizes());
}
