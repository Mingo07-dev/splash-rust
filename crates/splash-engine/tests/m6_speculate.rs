//! Decoding on M6 with its draft: greedy, the tokens it leaves without; drawn,
//! the same for the same seed; and how fast each comes.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> SPLASH_RUST_DRAFT=<folder> cargo test
//! -p splash-engine --release --test m6_speculate -- --ignored --nocapture`,
//! with the files of `scripts/oracle/dump_teacher_logits.py` in
//! `testdata/oracle/decode/teacher` and those of `scripts/oracle/dump_long.py`
//! in `testdata/oracle/long`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::drawn::check_drawn;
use common::{COUNT, Run, Text, compare, mean};
use splash_metal::Device;

#[test]
#[ignore = "needs the M6 GGUF and its draft (SPLASH_RUST_M6_GGUF, SPLASH_RUST_DRAFT)"]
fn a_draft_leaves_the_tokens_as_they_are() {
    let device = Device::new().unwrap();
    let file = common::m6();
    let (model, draft) = common::load(&device, &file);
    let check = |text: Text| compare(&device, &model, &draft, &text, COUNT);
    let texts = || common::teacher().into_iter().map(|(text, _)| text);
    let (runs, mut parted): (Vec<Run>, Vec<_>) = texts().map(check).unzip();
    println!("mean of the short texts: {}", mean(&runs));
    parted.extend(common::long().into_iter().map(|text| check(text).1));
    let parted: Vec<String> = parted.into_iter().flatten().collect();
    assert!(parted.is_empty(), "the draft changes {parted:?}");
    let texts: Vec<Text> = texts().collect();
    check_drawn(&device, &model, &draft, &texts, COUNT);
}
