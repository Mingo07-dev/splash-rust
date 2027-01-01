//! One fact in a haystack of up to 128K tokens, asked for after it: the most
//! memory that NemoChonk takes.
//!
//! Run: `SPLASH_RUST_NEMO_GGUF=<path> cargo test -p splash-engine --release
//! --test nemo_needle -- --ignored --nocapture`, with the ids of
//! `scripts/oracle/dump_nemo.py tokens` in `testdata/oracle/nemo/long`, where
//! it leaves its prompts in `needle.json`. `/usr/bin/time -l` around the test's
//! binary says the peak.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::needle::{Case, Chat};
use serde_json::json;
use splash_metal::Device;

const CASES: [Case; 2] = [(32_768, 50), (131_072, 50)];

#[test]
#[ignore = "needs NemoChonk's GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn a_fact_is_found_in_a_long_haystack() {
    let file = common::nemo();
    let device = Device::new().unwrap();
    let chat = Chat {
        metadata: &file.header().metadata,
        set: "nemo/long",
        variables: json!({"reasoning_effort": "low"}),
        answer: "[THINK][/THINK]",
        frame: 320,
    };
    chat.check(&device, || common::load_nemo(&device, &file), &CASES);
}
