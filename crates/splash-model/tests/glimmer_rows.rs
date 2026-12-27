//! The whole model on Muse Glimmer's weights in decode steps of independent
//! rows: a row's logits are the same bits whatever rows share its step, so that
//! a draft's leave what they would have left one by one. And how long the GPU
//! takes for a step of each size.
//!
//! Run with nothing else on the GPU: `SPLASH_RUST_GLIMMER_GGUF=<path> cargo
//! test -p splash-model --release --test glimmer_rows -- --ignored
//! --nocapture`, with the ids of `scripts/oracle/dump_long.py --family glimmer`
//! in `testdata/oracle/glimmer/long`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::glimmer::Glimmer;
use common::ids_of;
use common::steps::{DRAFT_ROWS, chunks, differing, drafts, logits_of};
use splash_model::glimmer::graph::Model;
use splash_model::selection::RowMode;

/// Tokens before the decode steps: few, and just under a window, which the
/// steps then move past.
const STARTS: [usize; 2] = [300, 2040];
/// Steps of each size.
const STEPS: usize = 4;
/// Tokens the steps take, at most.
const FORCED: usize = STEPS * DRAFT_ROWS;

#[test]
#[ignore = "needs Glimmer's GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn a_rows_logits_do_not_depend_on_its_steps_other_rows() {
    let glimmer = Glimmer::open();
    let device = &glimmer.device;
    let mut model = Model::load(device, &glimmer.file).unwrap();
    model.mode = RowMode::Independent;
    let ids = ids_of("glimmer/long", STARTS[1] + FORCED);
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
