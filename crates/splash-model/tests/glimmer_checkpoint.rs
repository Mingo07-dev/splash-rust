//! Muse Glimmer's NVFP4 checkpoint as the kernels read it, against its files
//! decoded on the CPU, and what it states against the GGUF's metadata.
//!
//! Run: `SPLASH_RUST_GLIMMER_NVFP4=<folder> SPLASH_RUST_GLIMMER_GGUF=<path> cargo
//! test -p splash-model --release --test glimmer_checkpoint -- --ignored --nocapture --test-threads=1`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::path::PathBuf;

use common::glimmer::{HIDDEN, check_segments};
use common::nvfp4::nvfp4_row;
use common::read_bf16;
use splash_gguf::GgufFile;
use splash_metal::{CommandGraph, Device};
use splash_model::float::{bf16_round, bf16_to_f32};
use splash_model::glimmer::Dimensions;
use splash_model::glimmer::checkpoint::Checkpoint;
use splash_model::glimmer::dimensions::GLIMMER_30B;
use splash_model::glimmer::weights::{EmbeddingWeights, WeightLoader};
use splash_model::ops::{embed_rows, embed_rows_f32};
use splash_model::planes::{Floats, Planes};
use splash_model::safetensors::{Dtype, Safetensors};

const MODEL: &str = "model.language_model";

struct Published {
    device: Device,
    checkpoint: Checkpoint,
    files: Safetensors,
}

impl Published {
    fn open() -> Self {
        let folder = std::env::var("SPLASH_RUST_GLIMMER_NVFP4");
        let folder = PathBuf::from(folder.expect("set SPLASH_RUST_GLIMMER_NVFP4"));
        Self {
            device: Device::new().unwrap(),
            checkpoint: Checkpoint::open(&folder).unwrap(),
            files: Safetensors::open(&folder).unwrap(),
        }
    }

    fn loader(&self) -> WeightLoader<'_> {
        WeightLoader::new(&self.device, &self.checkpoint, &GLIMMER_30B)
    }

    fn check(&self, module: &str, planes: &Planes) {
        let shape = [planes.rows as usize, planes.columns as usize];
        check_segments(&self.device, module, &[planes], |row| {
            nvfp4_row(&self.files, module, shape, row)
        });
    }

    fn norm(&self, name: &str) -> Vec<f32> {
        let bytes = self.files.bytes(name, &[HIDDEN as u32], Dtype::Bf16);
        let values = bytes.unwrap().as_chunks().0.iter();
        values
            .map(|&b| bf16_to_f32(u16::from_le_bytes(b)))
            .collect()
    }
}

#[test]
#[ignore = "needs the checkpoint (SPLASH_RUST_GLIMMER_NVFP4) and a GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn the_checkpoint_states_what_the_gguf_does() {
    let published = Published::open();
    let metadata = &published.checkpoint.metadata;
    assert_eq!(Dimensions::from_metadata(metadata).unwrap(), GLIMMER_30B);
    let path = std::env::var("SPLASH_RUST_GLIMMER_GGUF").expect("set SPLASH_RUST_GLIMMER_GGUF");
    let file = GgufFile::open(path).unwrap();
    for (key, value) in metadata.iter() {
        assert!(file.header().metadata.get(key) == Some(value), "{key}");
    }
}

#[test]
#[ignore = "needs the checkpoint (SPLASH_RUST_GLIMMER_NVFP4)"]
fn embedding_rows_are_the_stored_rows() {
    let published = Published::open();
    let device = &published.device;
    let source = &published.checkpoint;
    let weights = EmbeddingWeights::open(device, source, &GLIMMER_30B).unwrap();
    let tokens = [0u32, 1, 1234, 100_000, 202_047];
    let count = tokens.len() * HIDDEN;
    let wide = device.buffer_with(&vec![f32::NAN; count]).unwrap();
    let narrow = device.buffer_with(&vec![0x7FC0u16; count]).unwrap();
    let rows = weights.rows(device, &tokens).unwrap();
    let (places, table) = (&rows.places, &rows.table);
    let mut graph = CommandGraph::new();
    embed_rows_f32(
        &mut graph,
        places,
        table,
        &wide,
        table.count,
        GLIMMER_30B.hidden,
    );
    embed_rows(
        &mut graph,
        places,
        table,
        &narrow,
        table.count,
        GLIMMER_30B.hidden,
    );
    device.run(&graph).unwrap();
    let module = format!("{MODEL}.embed_tokens");
    let shape = [GLIMMER_30B.vocabulary as usize, HIDDEN];
    let row = |&token: &u32| nvfp4_row(&published.files, &module, shape, token as usize);
    let want: Vec<f32> = tokens.iter().flat_map(row).collect();
    let got: Vec<f32> = wide.read().unwrap();
    common::assert_close("fp32 rows", &got, &want, 1e-6, 0.0);
    let rounded: Vec<f32> = got.into_iter().map(bf16_round).collect();
    assert!(read_bf16(&narrow) == rounded, "bf16 rows");
}

#[test]
#[ignore = "needs the checkpoint (SPLASH_RUST_GLIMMER_NVFP4)"]
fn projections_are_the_stored_rows() {
    let published = Published::open();
    // The first and the last.
    for index in [0, GLIMMER_30B.layers - 1] {
        let layer = published.loader().layer(index).unwrap();
        let (attention, mlp) = (&layer.attention, &layer.mlp);
        let module = |part: &str| format!("{MODEL}.layers.{index}.{part}_proj");
        let [query, gate] = ["self_attn.q", "self_attn.gate"].map(module);
        let shape = [4096, HIDDEN];
        let planes = [&attention.query_gate];
        check_segments(&published.device, "queries and gate", &planes, |output| {
            let (head, within) = (output / 256, output % 256);
            let module = if within < 128 { &query } else { &gate };
            let row = head * 128 + within % 128;
            nvfp4_row(&published.files, module, shape, row)
        });
        for (part, planes) in [
            ("self_attn.k", &attention.key),
            ("self_attn.v", &attention.value),
            ("self_attn.o", &attention.output),
            ("mlp.gate", &mlp.gate),
            ("mlp.up", &mlp.up),
            ("mlp.down", &mlp.down),
        ] {
            published.check(&module(part), planes);
        }
    }
    let head = published.loader().head().unwrap();
    published.check("lm_head", &head.output);
}

/// A norm is stored as its distance from one; queries and keys have fixed ones.
#[test]
#[ignore = "needs the checkpoint (SPLASH_RUST_GLIMMER_NVFP4)"]
fn norms_add_what_is_stored_to_one() {
    let published = Published::open();
    let read = |floats: &Floats| floats.buffer.read::<f32>().unwrap();
    for index in 0..GLIMMER_30B.layers {
        let layer = published.loader().layer(index).unwrap();
        for (name, norm) in [
            ("input_layernorm", &layer.attention_norm),
            ("post_attention_layernorm", &layer.attention_post_norm),
            ("pre_feedforward_layernorm", &layer.mlp_norm),
            ("post_feedforward_layernorm", &layer.mlp_post_norm),
        ] {
            let name = format!("{MODEL}.layers.{index}.{name}.weight");
            let added = published.norm(&name);
            let want: Vec<f32> = added.iter().map(|added| 1.0 + added).collect();
            assert!(read(norm) == want, "{name}");
        }
        assert_eq!(read(&layer.attention.query_norm), [3.87; 128]);
        assert_eq!(read(&layer.attention.key_norm), [1.0; 128]);
    }
}
