//! Where the GPU's time of a drafted cycle goes: the verify step and the
//! draft's passes, kernel by kernel.
//!
//! Run with nothing else on the GPU: `SPLASH_RUST_DRAFT=<folder>
//! SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-model --release
//! --test m6_profile -- --ignored --nocapture`, with the ids of
//! `scripts/oracle/dump_long.py` in `testdata/oracle/long`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::path::PathBuf;

use common::profile::profile_cycle;
use common::{M6, oracle_ids};
use splash_model::draft::Draft;
use splash_model::qwen4::graph::Model;
use splash_model::selection::RowMode;

/// Tokens before the cycle.
const STARTS: [usize; 2] = [200, 6000];
/// Rows of the verify steps, up to a whole chain's.
const ROWS: [usize; 3] = [1, 3, 8];

#[test]
#[ignore = "needs the draft (SPLASH_RUST_DRAFT) and the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn a_cycles_time_by_kernel() {
    let m6 = M6::open();
    let device = &m6.device;
    let folder = PathBuf::from(std::env::var("SPLASH_RUST_DRAFT").expect("set SPLASH_RUST_DRAFT"));
    let mut model = Model::load(device, &m6.file).unwrap();
    let draft = Draft::load(device, &folder, &m6.file, &model).unwrap();
    let layers = &draft.dims.captured_layers;
    for start in STARTS {
        let ids = oracle_ids(start + ROWS[ROWS.len() - 1]);
        for mode in [RowMode::Shared, RowMode::Independent] {
            model.mode = mode;
            let draft = (mode == RowMode::Shared).then_some(&draft);
            profile_cycle(device, &model, layers, draft, (&ids, start), &ROWS);
        }
    }
}
