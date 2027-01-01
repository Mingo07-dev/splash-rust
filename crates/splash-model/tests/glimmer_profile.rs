//! Where the GPU's time of a drafted cycle goes on Muse Glimmer: the verify
//! step of each size and the draft's passes, kernel by kernel.
//!
//! Run with nothing else on the GPU: `SPLASH_RUST_GLIMMER_GGUF=<path>
//! SPLASH_RUST_GLIMMER_DRAFT=<folder> cargo test -p splash-model --release
//! --test glimmer_profile -- --ignored --nocapture`, with the ids of
//! `scripts/oracle/dump_long.py --family glimmer` in
//! `testdata/oracle/glimmer/long`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::path::PathBuf;

use common::glimmer::Glimmer;
use common::ids_of;
use common::profile::profile_cycle;
use splash_model::draft::Draft;
use splash_model::glimmer::graph::Model;
use splash_model::selection::RowMode;

/// Tokens before the cycle.
const STARTS: [usize; 2] = [300, 6000];
/// Rows of the verify steps, up to a whole chain's.
const ROWS: [usize; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

#[test]
#[ignore = "needs Glimmer's GGUF and its draft (SPLASH_RUST_GLIMMER_GGUF, SPLASH_RUST_GLIMMER_DRAFT)"]
fn a_cycles_time_by_kernel() {
    let glimmer = Glimmer::open();
    let device = &glimmer.device;
    let folder = std::env::var("SPLASH_RUST_GLIMMER_DRAFT").expect("set SPLASH_RUST_GLIMMER_DRAFT");
    let mut model = Model::load(device, &glimmer.file).unwrap();
    model.mode = RowMode::Independent;
    let draft = Draft::with_heads(device, &PathBuf::from(folder), &model, Vec::new()).unwrap();
    let layers = &draft.dims.captured_layers;
    for start in STARTS {
        let ids = ids_of("glimmer/long", start + ROWS.len());
        profile_cycle(device, &model, layers, Some(&draft), (&ids, start), &ROWS);
    }
}
