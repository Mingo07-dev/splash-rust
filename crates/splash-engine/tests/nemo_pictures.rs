//! Prompts with pictures on NemoChonk: greedy answers with the draft and
//! without, and a sequence that goes on from a prompt with the same pictures and
//! not from one with others. No engine here has answers to compare them with.
//!
//! Run: `SPLASH_RUST_NEMO_GGUF=<path> SPLASH_RUST_NEMO_MMPROJ=<path>
//! SPLASH_RUST_NEMO_DRAFT=<folder> cargo test -p splash-engine --release --test
//! nemo_pictures -- --ignored --nocapture`, with the files of
//! `scripts/oracle/dump_vision.py pixels --family nemochonk` and
//! `scripts/oracle/dump_nemo.py` (`tokens` and `pictures`) in
//! `testdata/oracle/nemo`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::pictures::{Tower, answers_the_oracle, goes_on_from_the_same_alone};
use splash_metal::Device;

/// All in one test: two would load the model twice at once.
#[test]
#[ignore = "needs NemoChonk's GGUF, its projector and its draft (SPLASH_RUST_NEMO_GGUF, SPLASH_RUST_NEMO_MMPROJ, SPLASH_RUST_NEMO_DRAFT)"]
fn the_draft_changes_no_answer_about_pictures_which_are_gone_on_from() {
    let file = common::nemo();
    let device = Device::new().unwrap();
    let model = common::load_nemo(&device, &file);
    let draft = common::nemo_draft(&device, &file, &model);
    let tower = Tower::load(&device, "SPLASH_RUST_NEMO_MMPROJ");
    answers_the_oracle("nemo", &[], &device, &model, &draft, &tower);
    let long = common::long_ids("nemo/long");
    goes_on_from_the_same_alone("nemo", &device, &model, &draft, &tower, &long);
}
