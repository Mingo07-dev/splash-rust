//! Prompts with pictures on Muse Glimmer: greedy answers against splash-m1's,
//! with the draft and without, and a sequence that goes on from a prompt with
//! the same pictures and not from one with others.
//!
//! Run: `SPLASH_RUST_GLIMMER_GGUF=<path> SPLASH_RUST_GLIMMER_MMPROJ=<path>
//! SPLASH_RUST_GLIMMER_DRAFT=<folder> cargo test -p splash-engine --release
//! --test glimmer_pictures -- --ignored --nocapture --test-threads=1`, with the
//! files of `scripts/oracle/dump_vision.py` in `testdata/oracle/glimmer/vision`
//! and those of `scripts/oracle/dump_long.py --family glimmer` in
//! `testdata/oracle/glimmer/long`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::pictures::{Tower, answers_the_oracle, goes_on_from_the_same_alone};
use splash_metal::Device;

/// All in one test: two would load the model twice at once.
#[test]
#[ignore = "needs Glimmer's GGUF, projector and draft (SPLASH_RUST_GLIMMER_GGUF, SPLASH_RUST_GLIMMER_MMPROJ, SPLASH_RUST_GLIMMER_DRAFT)"]
fn pictures_are_answers_the_oracle_and_gone_on_from() {
    let file = common::glimmer();
    let device = Device::new().unwrap();
    let model = common::load_glimmer(&device, &file);
    let draft = common::glimmer_draft(&device, &file, &model);
    let tower = Tower::load(&device, "SPLASH_RUST_GLIMMER_MMPROJ");
    answers_the_oracle("glimmer", &[], &device, &model, &draft, &tower);
    let long = &common::streams("glimmer/long")
        .pop()
        .expect("long texts")
        .prompt;
    goes_on_from_the_same_alone("glimmer", &device, &model, &draft, &tower, long);
}
