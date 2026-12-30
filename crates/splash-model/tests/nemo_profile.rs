//! Where the GPU's time of a step goes on NemoChonk, kernel by kernel.
//!
//! Run with nothing else on the GPU: `SPLASH_RUST_NEMO_GGUF=<path> cargo test
//! -p splash-model --release --test nemo_profile -- --ignored --nocapture`,
//! with the ids of `scripts/oracle/dump_nemo.py tokens` in
//! `testdata/oracle/nemo/long`. `a_cycles_time_by_kernel` needs the draft's
//! folder in `SPLASH_RUST_NEMO_DRAFT` too.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::path::PathBuf;
use std::time::{Duration, Instant};

use common::ids_of;
use common::nemo::Nemo;
use common::profile::profile_cycle;
use common::rows::run;
use splash_metal::CommandGraph;
use splash_model::draft::Draft;
use splash_model::nemochonk::graph::Model;
use splash_model::ops::Tree;
use splash_model::selection::RowMode;
use splash_model::target::{TargetModel, TargetStates};

/// Tokens before the steps: at the second start the attention selects its keys.
const STARTS: [usize; 2] = [300, 6000];
/// Rows of the steps.
const ROWS: [usize; 4] = [1, 2, 4, 8];
/// Rows of the verify steps, up to a whole chain's.
const VERIFIED: [usize; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
/// Steps of a stream that are timed.
const STEPS: usize = 40;

#[test]
#[ignore = "needs NemoChonk's GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn a_steps_time_by_kernel() {
    let nemo = Nemo::open();
    let mut model = Model::load(&nemo.device, &nemo.file).unwrap();
    model.mode = RowMode::Independent;
    for start in STARTS {
        let ids = ids_of("nemo/long", start + ROWS[ROWS.len() - 1]);
        profile_cycle(&nemo.device, &model, &[], None, (&ids, start), &ROWS);
    }
}

/// Of a drafted cycle: the verify step of each size and the draft's passes.
#[test]
#[ignore = "needs NemoChonk's GGUF and its draft (SPLASH_RUST_NEMO_GGUF, SPLASH_RUST_NEMO_DRAFT)"]
fn a_cycles_time_by_kernel() {
    let nemo = Nemo::open();
    let device = &nemo.device;
    let folder = std::env::var("SPLASH_RUST_NEMO_DRAFT").expect("set SPLASH_RUST_NEMO_DRAFT");
    let mut model = Model::load(device, &nemo.file).unwrap();
    model.mode = RowMode::Independent;
    let draft = Draft::load(device, &PathBuf::from(folder), &nemo.file, &model).unwrap();
    let layers = &draft.dims.captured_layers;
    for start in STARTS {
        let ids = ids_of("nemo/long", start + VERIFIED.len());
        profile_cycle(
            device,
            &model,
            layers,
            Some(&draft),
            (&ids, start),
            &VERIFIED,
        );
    }
}

/// Each step runs twice: the second time its experts were read just before, as
/// all runs but the first of [`a_steps_time_by_kernel`] find them.
#[test]
#[ignore = "needs NemoChonk's GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn a_streams_steps_against_the_same_ones_again() {
    let nemo = Nemo::open();
    let device = &nemo.device;
    let mut model = Model::load(device, &nemo.file).unwrap();
    model.mode = RowMode::Independent;
    let start = STARTS[0];
    let ids = ids_of("nemo/long", start + STEPS);
    let tokens = ids.len() as u32;
    let scratch = TargetModel::scratch(&model, device, 1, tokens, tokens).unwrap();
    let mut states = TargetModel::states(&model, device, 1, tokens).unwrap();
    let step = model.prompt(device, &mut states, 0, &ids[..start], &[]);
    let step = step.unwrap();
    run(device, |g| model.decode(g, &step, &scratch).unwrap());
    states.keep_prompt(&step);
    let trees = [Tree::chain(1).unwrap()];
    let mut sums = [Duration::ZERO; 5];
    for token in &ids[start..] {
        let started = Instant::now();
        let next = [std::slice::from_ref(token)];
        let step = model.step_trees(device, &mut states, &[0], &next, &trees);
        let step = step.unwrap();
        let mut graph = CommandGraph::new();
        model.decode(&mut graph, &step, &scratch).unwrap();
        let built = started.elapsed();
        let [new, again] = [(); 2].map(|()| device.run(&graph).unwrap());
        let times = [
            built,
            new.gpu_time,
            new.wall_time,
            again.gpu_time,
            again.wall_time,
        ];
        for (sum, time) in sums.iter_mut().zip(times) {
            *sum += time;
        }
        states.keep_prompt(&step);
    }
    let [built, new, waited, again, waited_again] =
        sums.map(|sum| sum.as_secs_f64() * 1e3 / STEPS as f64);
    println!(
        "a step: {built:.2} ms to build, {new:.2} on the GPU ({waited:.2} waited), \
         the same again {again:.2} ({waited_again:.2})"
    );
}
