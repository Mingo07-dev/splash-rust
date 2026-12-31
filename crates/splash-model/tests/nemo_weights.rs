//! NemoChonk's projections as the kernels read them, against the CPU reference
//! on the file's stored rows: of every combination of types the file has.
//!
//! Run: `SPLASH_RUST_NEMO_GGUF=<path> cargo test -p splash-model --release --test nemo_weights -- --ignored --nocapture`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::collections::BTreeSet;
use std::iter::once;
use std::slice::from_ref;

use common::nemo::Nemo;
use common::{BF16_ERROR, assert_projects, half_round, project, sample, stored};
use splash_gguf::TensorType;
use splash_model::nemochonk::dimensions::NEMO_95B;
use splash_model::nemochonk::weights::{FeedForwardWeights, MixerWeights, WeightLoader};
use splash_model::planes::Planes;
use splash_model::selection::RowMode;

/// The row `output` of the `tensors` one after another; zeros past the last.
fn row_of(nemo: &Nemo, tensors: &[String], columns: usize, mut output: usize) -> Vec<f32> {
    for name in tensors {
        let elements: u64 = nemo.file.tensor(name).expect(name).dims.iter().product();
        let rows = elements as usize / columns;
        if output < rows {
            return stored(&nemo.file, name, columns, once(output));
        }
        output -= rows;
    }
    vec![0.0; columns]
}

/// Projects 1 to 100 rows by the `segments` that hold `tensors`, through every
/// tile, and checks some of the outputs.
fn check(nemo: &Nemo, tensors: &[String], segments: &[Planes]) {
    let segments: Vec<&Planes> = segments.iter().collect();
    let outputs: usize = segments.iter().map(|s| s.rows as usize).sum();
    let columns = segments[0].columns as usize;
    let checked: Vec<usize> = (0..outputs).step_by((outputs / 300).max(1) | 1).collect();
    let rows_of = checked.iter();
    let dense: Vec<f32> = rows_of
        .flat_map(|&output| row_of(nemo, tensors, columns, output))
        .collect();
    // The weights as the tile of more than 32 rows decodes them.
    let halves: Vec<f32> = dense.iter().map(|&w| half_round(w)).collect();
    let formats: Vec<_> = segments.iter().map(|s| s.format.name).collect();
    println!("{} ({})", tensors.join(", "), formats.join(", "));
    for rows in [1, 2, 8, 32, 33, 100] {
        let input = sample(rows, columns, 1.0);
        let modes: &[RowMode] = match rows {
            ..=32 => &[RowMode::Shared, RowMode::Independent],
            _ => &[RowMode::Shared],
        };
        let dense = if rows > 32 { &halves } else { &dense };
        for &mode in modes {
            for (dtype, rounding) in [(TensorType::F32, 0.0), (TensorType::BF16, BF16_ERROR)] {
                let (device, stride) = (&nemo.device, outputs as u32);
                let rows = rows as u32;
                let got = project(device, mode, &segments, &input, None, rows, dtype, stride);
                let label = format!("{tensors:?}, {rows} rows to {}, {mode:?}", dtype.name());
                assert_projects(&label, &got, &input, dense, outputs, &checked, rounding);
            }
        }
    }
}

#[test]
#[ignore = "needs the NemoChonk GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn projections_of_every_type_match_the_stored_rows() {
    let nemo = Nemo::open();
    let mut seen = BTreeSet::new();
    // A projection of tensors, unless one like it was checked.
    let mut take = |tensors: Vec<String>, segments: &[Planes]| {
        // Without its layer.
        let role = tensors[0].splitn(3, '.').last().unwrap().to_owned();
        let types: Vec<_> = tensors
            .iter()
            .map(|name| nemo.file.tensor(name).expect(name).dtype.name())
            .collect();
        if seen.insert((role, types)) {
            check(&nemo, &tensors, segments);
        }
    };
    for index in 0..NEMO_95B.layers {
        let layer = nemo.layer(index);
        let names = |parts: &[&str]| -> Vec<String> {
            let name = |part: &&str| format!("blk.{index}.{part}.weight");
            parts.iter().map(name).collect()
        };
        match &layer.mixer {
            MixerWeights::Gdp(gdp) => {
                let joint = names(&["attn_q", "attn_k", "attn_v", "attn_gate"]);
                take(joint, &gdp.qkvg);
                take(names(&["ssm_beta", "ssm_alpha"]), from_ref(&gdp.beta_alpha));
                take(names(&["attn_output"]), from_ref(&gdp.output));
            }
            MixerWeights::SparseAttention(attention) => {
                take(names(&["attn_q", "attn_k", "attn_v"]), &attention.qkv);
                take(names(&["attn_output"]), from_ref(&attention.output));
                let (query, key) = (&attention.indexer_query, &attention.indexer_key);
                take(names(&["indexer.attn_q_b"]), from_ref(query));
                take(names(&["indexer.attn_k"]), from_ref(key));
            }
        }
        match layer.feed_forward.map(|block| block.weights) {
            Some(FeedForwardWeights::Dense(dense)) => {
                take(names(&["ffn_up"]), from_ref(&dense.up));
                take(names(&["ffn_down"]), from_ref(&dense.down));
            }
            Some(FeedForwardWeights::Experts(moe)) => {
                take(names(&["ffn_latent_down"]), from_ref(&moe.latent_down));
                take(names(&["ffn_latent_up"]), from_ref(&moe.latent_up));
                take(names(&["ffn_up_shexp"]), from_ref(&moe.shared.up));
                take(names(&["ffn_down_shexp"]), from_ref(&moe.shared.down));
            }
            None => {}
        }
    }
    let head = WeightLoader::new(&nemo.device, &nemo.file, &NEMO_95B).head();
    take(
        vec!["output.weight".into()],
        from_ref(&head.unwrap().output),
    );
}
