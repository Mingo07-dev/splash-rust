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
use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_model::glimmer::graph::Model;
use splash_model::selection::RowMode;

/// How far splash-m1's own tokens lie below the tool's best at most (0.132 when
/// measured).
const NEAR_TIE: f64 = 0.15;

/// Runs the texts freely, one row a step, with rows that round as the commands
/// have them.
#[test]
#[ignore = "needs Glimmer's GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn free_runs_choose_the_tools_best_tokens() {
    let path = std::env::var("SPLASH_RUST_GLIMMER_GGUF").expect("set SPLASH_RUST_GLIMMER_GGUF");
    let file = GgufFile::open(&path).expect("Glimmer's GGUF opens");
    let device = Device::new().unwrap();
    let mut model = Model::load(&device, &file).unwrap();
    model.mode = RowMode::Independent;
    for (text, file) in common::teacher_of("glimmer/decode") {
        let Some(parting) = compare_free_run(&device, &model, &text, &file) else {
            continue;
        };
        // splash-m1's token is a near tie behind it: it decodes in the larger
        // steps of its draft, which round otherwise.
        assert_eq!(parting.behind, Some(0.0), "{}: not the best", text.name);
        let near = parting.served_behind.is_some_and(|b| b <= NEAR_TIE);
        assert!(near, "{}: no near tie", text.name);
    }
}
