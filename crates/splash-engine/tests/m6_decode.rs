//! Greedy decoding on M6's weights, against the tokens of upstream's
//! teacher-logits tool.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-engine --release
//! --test m6_decode -- --ignored`, with the files of
//! `scripts/oracle/dump_teacher_logits.py` in `testdata/oracle/decode/teacher`
//! and the streams of `scripts/oracle/dump_long.py` in `testdata/oracle/long`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::free::{compare_free_run, free_run};
use common::{Text, shared};
use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_model::qwen4::graph::Model;

/// Runs every text freely, one row a step. splash-m1 decodes in the larger
/// steps of its draft, which round otherwise, so where the two part is
/// reported and only a text without near ties must match to its end.
#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn free_runs_leave_the_oracles_tokens() {
    let path = std::env::var("SPLASH_RUST_M6_GGUF").expect("set SPLASH_RUST_M6_GGUF");
    let file = GgufFile::open(&path).expect("the M6 GGUF opens");
    let device = Device::new().unwrap();
    let model = Model::load(&device, &file).unwrap();
    let mut counted = false;
    for (text, file) in common::teacher() {
        let parting = compare_free_run(&device, &model, &text, &file);
        if text.name == "text_count" {
            assert!(parting.is_none(), "{}: they part", text.name);
            counted = true;
        }
    }
    assert!(counted, "text_count is missing");
    // Where the long ones part is only reported, as for the short texts.
    for Text {
        name,
        prompt,
        after,
    } in common::long()
    {
        let got = free_run(&device, &model, &prompt, after.len());
        let same = shared(&got, &after);
        println!("{name}: {same} of {} tokens", after.len());
    }
}
