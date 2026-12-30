//! The whole model on NemoChonk's weights in decode steps of independent
//! rows: a row's logits are the same bits whatever rows share its step, so that
//! a draft's leave what they would have left one by one. And how long the GPU
//! takes for a step of each size.
//!
//! Run with nothing else on the GPU: `SPLASH_RUST_NEMO_GGUF=<path> cargo
//! test -p splash-model --release --test nemo_rows -- --ignored
//! --nocapture`, with the ids of `scripts/oracle/dump_nemo.py tokens` in
//! `testdata/oracle/nemo/long`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::ids_of;
use common::nemo::Nemo;
use common::rows::run;
use common::steps::{DRAFT_ROWS, chunks, differing, drafts, logits_after, logits_of};
use splash_model::nemochonk::graph::Model;
use splash_model::ops::MAX_PROMPT_ROWS;
use splash_model::selection::RowMode;
use splash_model::target::{TargetModel, TargetStates};

/// Tokens before the decode steps: few, and just under those from which a row
/// attends to a selection of its keys.
const STARTS: [usize; 2] = [300, 2040];
/// Steps of each size.
const STEPS: usize = 4;
/// Tokens the steps take, at most.
const FORCED: usize = STEPS * DRAFT_ROWS;

#[test]
#[ignore = "needs NemoChonk's GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn a_rows_logits_do_not_depend_on_its_steps_other_rows() {
    let nemo = Nemo::open();
    let device = &nemo.device;
    let mut model = Model::load(device, &nemo.file).unwrap();
    model.mode = RowMode::Independent;
    let ids = ids_of("nemo/long", STARTS[1] + FORCED);
    let mut failed = Vec::new();
    for start in STARTS {
        let (prompt, forced) = (&ids[..start], &ids[start..][..FORCED]);
        let (alone, one) = logits_of(device, &model, prompt, &chunks(forced, 1));
        println!("after {start}: {one:.1?} a row");
        let chunked = (2..=DRAFT_ROWS).map(|rows| {
            (
                format!("steps of {rows}"),
                chunks(&forced[..STEPS * rows], rows),
            )
        });
        for (name, steps) in chunked.chain([("drafts".to_owned(), drafts(forced))]) {
            let (got, time) = logits_of(device, &model, prompt, &steps);
            let differing = differing(&alone[..got.len()], &got);
            println!("  {name}: {time:.1?} a step, rows that differ: {differing:?}");
            if !differing.is_empty() {
                failed.push((start, name));
            }
        }
    }
    assert!(failed.is_empty(), "other bits: {failed:?}");
}

/// Times the same steps run again.
const AGAIN: usize = 40;

#[test]
#[ignore = "needs NemoChonk's GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn the_same_steps_leave_the_same_bits_every_time() {
    let nemo = Nemo::open();
    let device = &nemo.device;
    let mut model = Model::load(device, &nemo.file).unwrap();
    model.mode = RowMode::Independent;
    let start = STARTS[1];
    let ids = ids_of("nemo/long", start + FORCED);
    let (prompt, forced) = (&ids[..start], &ids[start..]);
    let steps = chunks(forced, 1);
    let tokens = (start + FORCED) as u32;
    let scratch = TargetModel::scratch(&model, device, 1, MAX_PROMPT_ROWS, tokens).unwrap();
    let mut states = TargetModel::states(&model, device, 1, tokens).unwrap();
    let step = TargetModel::prompt(&model, device, &mut states, 0, prompt, &[]).unwrap();
    run(device, |g| model.decode(g, &step, &scratch).unwrap());
    states.keep_prompt(&step);
    let before = states.checkpoint().unwrap();
    let mut first = None;
    let mut failed = Vec::new();
    for time in 0..AGAIN {
        states.restore(&before).unwrap();
        let (got, _) = logits_after(device, &model, &mut states, &scratch, &steps);
        let want = first.get_or_insert_with(|| got.clone());
        let differing = differing(want, &got);
        if !differing.is_empty() {
            println!("time {time}: rows that differ: {differing:?}");
            failed.push(time);
        }
    }
    assert!(failed.is_empty(), "other bits at times {failed:?}");
}
