//! Decoding on M6 after prompts like those of real use: the draft leaves the
//! tokens as they are, and how fast they come.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> SPLASH_RUST_DRAFT=<folder> cargo test
//! -p splash-engine --release --test m6_use -- --ignored --nocapture`, with the
//! files of `scripts/oracle/dump_use.py` in `testdata/oracle/use`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::{COUNT, Run, compare, mean};
use splash_metal::Device;

#[test]
#[ignore = "needs the M6 GGUF and its draft (SPLASH_RUST_M6_GGUF, SPLASH_RUST_DRAFT)"]
fn a_draft_leaves_the_tokens_of_real_use_as_they_are() {
    let device = Device::new().unwrap();
    let file = common::m6();
    let (model, draft) = common::load(&device, &file);
    let texts = common::in_use();
    let compared = texts
        .iter()
        .map(|text| compare(&device, &model, &draft, text, COUNT));
    let (runs, parted): (Vec<Run>, Vec<_>) = compared.unzip();
    println!("mean of real use: {}", mean(&runs));
    let parted: Vec<String> = parted.into_iter().flatten().collect();
    assert!(parted.is_empty(), "the draft changes {parted:?}");
}
