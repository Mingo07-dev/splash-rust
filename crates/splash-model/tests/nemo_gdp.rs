//! NemoChonk's GDP layers over decode steps and prompts, against the CPU
//! recurrence.
//!
//! Run: `SPLASH_RUST_NEMO_GGUF=<path> cargo test -p splash-model --release --test nemo_gdp -- --ignored --nocapture`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::slice::from_ref;

use common::nemo::{HIDDEN, Nemo, rows_of};
use common::relative_error;
use splash_metal::CommandGraph;
use splash_model::nemochonk::dimensions::NEMO_95B;
use splash_model::nemochonk::state::GdpState;
use splash_model::nemochonk::weights::MixerWeights;
use splash_model::ops::{GdpScratch, gdp};
use splash_model::reference;

const QKVG: usize = 18_432;
const BETA_ALPHA: usize = 128;
const MIXED: usize = 16_896;
const OUTPUT: usize = 1536;
/// Error of a head's row or memory, relative to its norm: fp32 throughout but
/// for the row's last rounding to bf16.
const OUTPUT_ERROR: f32 = 1.01 / 256.0;
const MEMORY_ERROR: f32 = 1e-4;

/// Runs `index`-th GDP layer `layer` over the steps' rows and checks each
/// step's output and state.
fn check(nemo: &Nemo, layer: u32, index: usize, steps: &[u32]) {
    let MixerWeights::Gdp(weights) = nemo.layer(layer).mixer else {
        panic!("layer {layer} is not a GDP layer");
    };
    let reference = reference::Gdp {
        dims: &NEMO_95B,
        convolution: nemo.tensor(layer, "ssm_conv1d.weight", 4),
        a: nemo.tensor(layer, "ssm_a.weight", 1),
        dt_bias: nemo.tensor(layer, "ssm_dt.bias", 1),
        norm: nemo.tensor(layer, "ssm_norm.weight", OUTPUT),
    };
    let total: u32 = steps.iter().sum();
    let inputs = nemo.hidden_rows(total as usize);
    let most = *steps.iter().max().unwrap();
    let scratch = GdpScratch::new(&nemo.device, &NEMO_95B, most).unwrap();
    let mut state = GdpState::new(&nemo.device, &NEMO_95B, Vec::new()).unwrap();
    let mut want = reference::GdpState::new(&NEMO_95B);
    let (mut worst_output, mut worst_memory) = (0f32, 0f32);
    let mut first = 0;
    for &rows in steps {
        let count = rows as usize;
        let input = &inputs[first * HIDDEN..][..count * HIDDEN];
        first += count;
        let qkvg = nemo.project(&weights.qkvg, input, count);
        let beta_alpha = nemo.project(from_ref(&weights.beta_alpha), input, count);
        let output = nemo.room(count * OUTPUT);
        let step = state.step(rows);
        nemo.run(|g| {
            let packed = [&qkvg, &beta_alpha];
            gdp(
                g, &NEMO_95B, &weights, index, &step, packed, &output, &scratch,
            )
            .unwrap();
        });
        state.accept(&mut CommandGraph::new(), rows).unwrap();

        let (qkvg, beta_alpha) = (
            rows_of(&qkvg, count, QKVG),
            rows_of(&beta_alpha, count, BETA_ALPHA),
        );
        let packed = qkvg.chunks(QKVG).zip(beta_alpha.chunks(BETA_ALPHA));
        let ahead: Vec<f32> = packed
            .flat_map(|(qkvg, ba)| reference.step(&mut want, qkvg, &ba[..96]))
            .collect();
        let got = rows_of(&output, count, OUTPUT);
        worst_output = worst_output.max(relative_error(&got, &ahead, 64));
        let [history, memory] = step.layout.parts(state.current(), index).unwrap();
        let history = history.read::<f32>().unwrap();
        assert_eq!(history[..3 * MIXED], want.history, "layer {layer}: history");
        let memory = memory.read::<f32>().unwrap();
        worst_memory = worst_memory.max(relative_error(&memory, &want.memory, 64 * 128));
    }
    println!("layer {layer}, steps {steps:?}: output {worst_output:e}, memory {worst_memory:e}");
    assert!(worst_output <= OUTPUT_ERROR, "layer {layer}: output");
    assert!(worst_memory <= MEMORY_ERROR, "layer {layer}: memory");
}

#[test]
#[ignore = "needs the NemoChonk GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn single_rows_and_prompts_follow_the_recurrence() {
    let nemo = Nemo::open();
    check(&nemo, 0, 0, &[1, 1, 1, 1, 1, 2, 1]);
    // The last GDP layer: its part of the cells is the last too.
    check(&nemo, 39, 31, &[37, 1, 6, 8, 1, 9, 1]);
}
