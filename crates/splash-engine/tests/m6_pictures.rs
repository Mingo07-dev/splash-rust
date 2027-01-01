//! Prompts with pictures on M6: greedy answers against splash-m1's, with the
//! draft and without, and a sequence that goes on from a prompt with the same
//! pictures and not from one with others.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> SPLASH_RUST_M6_MMPROJ=<path>
//! SPLASH_RUST_DRAFT=<folder> cargo test -p splash-engine --release --test
//! m6_pictures -- --ignored --nocapture`, with the files of
//! `scripts/oracle/dump_vision.py --family qwen4` in
//! `testdata/oracle/qwen4/vision` and those of `scripts/oracle/dump_long.py` in
//! `testdata/oracle/long`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::pictures::{Tower, answers_the_oracle, goes_on_from_the_same_alone};
use splash_metal::Device;

/// The answers that leave splash-m1's where the two tokens lie more than 0.15
/// apart, 0.155 to 1.73, and after how many tokens. M6's rounding moves such
/// margins further: one step of bf16 up or down in the rows a prompt begins with
/// moves that of the two best tokens after it by 0.95 (median; 7.4 at most) with
/// a picture and by 0.22 (2.2) in a text, and other cuts of the prompt into steps
/// do as much (1.00 and 0.26).
const PARTED: [(&str, usize); 11] = [
    ("tie", 9),
    ("nearly_full", 0),
    ("over", 0),
    ("transparent", 15),
    ("grey", 35),
    ("grey16", 21),
    ("palette", 17),
    ("photo420", 0),
    ("mirrored", 0),
    ("two", 48),
    ("tool_picture", 69),
];

/// All in one test: two would load the model twice at once.
#[test]
#[ignore = "needs the M6 GGUF, a projector and the draft (SPLASH_RUST_M6_GGUF, SPLASH_RUST_M6_MMPROJ, SPLASH_RUST_DRAFT)"]
fn pictures_are_gone_on_from_and_answered_as_splash_m1() {
    let file = common::m6();
    let device = Device::new().unwrap();
    let (model, draft) = common::load(&device, &file);
    let tower = Tower::load(&device, "SPLASH_RUST_M6_MMPROJ");
    let long = &common::streams("long").pop().expect("long texts").prompt;
    goes_on_from_the_same_alone("qwen4", &device, &model, &draft, &tower, long);
    answers_the_oracle("qwen4", &PARTED, &device, &model, &draft, &tower);
}
