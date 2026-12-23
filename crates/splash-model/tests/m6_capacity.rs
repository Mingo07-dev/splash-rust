//! The whole model on M6's weights with as many tokens as the dense attention
//! reads, in lanes of several capacities.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-model --release
//! --test m6_capacity -- --ignored`, with the ids of
//! `scripts/oracle/dump_long.py` in `testdata/oracle/long`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::*;
use splash_metal::CommandGraph;
use splash_model::qwen4::graph::{Model, States};
use splash_model::reference::argmax;

/// Tokens of the long context.
const LONG: u32 = 131_072;
/// Mean error of the logits of the same tokens in steps of other sizes, which
/// take other kernels and round otherwise (0.13 when measured).
const STEP_ERROR: f32 = 0.4;

/// The logits after `ids`, a prompt's step of `prompt` rows and then a decode
/// step, in a lane of `capacity` tokens.
fn last_logits(m6: &M6, model: &Model, ids: &[u32], prompt: usize, capacity: u32) -> Vec<f32> {
    let device = &m6.device;
    let scratch = model.scratch(device, 1, prompt as u32, capacity).unwrap();
    let mut states = States::new(device, &model.dims, 1, capacity).unwrap();
    let (prompt, rest) = ids.split_at(prompt);
    let step = model.prompt(device, &mut states, 0, prompt).unwrap();
    m6.run(|g| model.decode(g, &step, &scratch).unwrap());
    states.keep_prompt(&step);
    let step = model.step(device, &mut states, &[0], &[rest]).unwrap();
    m6.run(|g| model.decode(g, &step, &scratch).unwrap());
    let row = model.dims.vocabulary as usize * size_of::<f32>();
    let last = scratch.logits.view((rest.len() - 1) * row, row).unwrap();
    last.read().unwrap()
}

/// The dense attention reads up to 2051 tokens, the same in a long context's
/// extent as in one of their own.
#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn a_full_dense_history_is_the_same_in_a_long_context() {
    let m6 = M6::open();
    let model = Model::load(&m6.device, &m6.file).unwrap();
    let most = model.dims.dense_tokens();
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/oracle/long/ids.u32"
    );
    let bytes = std::fs::read(path).expect("the ids of dump_long.py");
    let ids: Vec<u32> = bytes
        .as_chunks()
        .0
        .iter()
        .take(most as usize + 1)
        .map(|&id| u32::from_le_bytes(id))
        .collect();
    let (ids, next) = ids.split_at(most as usize);
    let own = last_logits(&m6, &model, ids, 2048, most);
    let long = last_logits(&m6, &model, ids, 2048, LONG);
    assert!(own == long, "the capacity changes the logits");
    // Other steps round otherwise, but read the same history.
    let split = last_logits(&m6, &model, ids, 2040, most);
    let errors = own.iter().zip(&split).map(|(a, b)| (a - b).abs());
    let error = errors.sum::<f32>() / own.len() as f32;
    println!(
        "2040 and 11 rows: logits off by {error}, best {}",
        argmax(&own)
    );
    assert!(error <= STEP_ERROR, "logits off by {error}");
    assert_eq!(argmax(&own), argmax(&split));

    let mut states = States::new(&m6.device, &model.dims, 1, LONG).unwrap();
    let scratch = model.scratch(&m6.device, 1, 2048, LONG).unwrap();
    let step = model
        .prompt(&m6.device, &mut states, 0, &ids[..2048])
        .unwrap();
    m6.run(|g| model.decode(g, &step, &scratch).unwrap());
    states.keep_prompt(&step);
    let past = [&ids[2048..], next].concat();
    let step = model.step(&m6.device, &mut states, &[0], &[&past]).unwrap();
    let mut graph = CommandGraph::new();
    let refused = model.decode(&mut graph, &step, &scratch);
    assert!(
        refused.is_err(),
        "no decode step takes the sparse attention yet"
    );
}
