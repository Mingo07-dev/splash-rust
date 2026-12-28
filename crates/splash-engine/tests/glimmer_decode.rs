//! Greedy decoding on Muse Glimmer's weights, against the streams splash-m1
//! served and the logits of upstream's teacher-logits tool along them.
//!
//! Run: `SPLASH_RUST_GLIMMER_GGUF=<path> cargo test -p splash-engine --release
//! --test glimmer_decode -- --ignored --nocapture`, with the files of
//! `scripts/oracle/dump_teacher_logits.py --family glimmer` in
//! `testdata/oracle/glimmer/decode/teacher`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::free::compare_free_run;
use splash_metal::Device;

/// How far our tokens and splash-m1's lie below the tool's best at most, where
/// they part (0.132 when measured).
const NEAR_TIE: f64 = 0.15;

/// Runs the texts freely, one row a step, with rows that round as the commands
/// have them.
#[test]
#[ignore = "needs Glimmer's GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn free_runs_part_from_the_oracles_at_near_ties() {
    let file = common::glimmer();
    let device = Device::new().unwrap();
    let model = common::load_glimmer(&device, &file);
    for (text, file) in common::teacher_of("glimmer/decode") {
        let Some(parting) = compare_free_run(&device, &model, &text, &file) else {
            continue;
        };
        // The tool, splash-m1 with its draft and our tiles each round otherwise.
        for behind in [parting.behind, parting.served_behind] {
            let near = behind.is_some_and(|b| b <= NEAR_TIE);
            assert!(near, "{}: {behind:?} is no near tie", text.name);
        }
    }
}
