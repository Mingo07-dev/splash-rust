//! Greedy decoding on NemoChonk's weights, against the streams iansltx's
//! engine served and the logits it leaves along them.
//!
//! Run: `SPLASH_RUST_NEMO_GGUF=<path> cargo test -p splash-engine --release
//! --test nemo_decode -- --ignored --nocapture`, with the files of
//! `scripts/oracle/dump_nemo.py decode` in `testdata/oracle/nemo/decode`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::free::compare_free_run;
use splash_metal::Device;

/// How far our tokens and the engine's lie below its best at most, where they
/// part (0.40 when measured): the margin of `nemo_teacher` in `splash-model`,
/// whose forced rows lie up to 0.78 below. The engine is up to 1.95 from itself.
const NEAR_TIE: f64 = 0.8;
/// Where the engine parts from itself no less, computing the same rows as the
/// last ones of longer prompts: the text, the row and by how much.
const UNSETTLED: (&str, usize, f64) = ("chat_code_rust", 38, 1.96);

/// Runs the texts freely, one row a step, with rows that round as the commands
/// have them.
#[test]
#[ignore = "needs NemoChonk's GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn free_runs_part_from_the_oracles_at_near_ties() {
    let file = common::nemo();
    let device = Device::new().unwrap();
    let model = common::load_nemo(&device, &file);
    let mut far = Vec::new();
    for (text, file) in common::teacher_of("nemo/decode") {
        let Some(parting) = compare_free_run(&device, &model, &text, &file) else {
            continue;
        };
        let (name, row, unsettled) = UNSETTLED;
        let most = if (text.name.as_str(), parting.row) == (name, row) {
            unsettled
        } else {
            NEAR_TIE
        };
        let near = |behind: Option<f64>| behind.is_some_and(|b| b <= most);
        if !near(parting.behind) || !near(parting.served_behind) {
            far.push(text.name);
        }
    }
    assert!(far.is_empty(), "no near ties: {far:?}");
}
