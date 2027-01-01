//! One fact in a haystack of up to 512K tokens, asked for after it.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-engine --release
//! --test m6_needle -- --ignored --nocapture`, with the ids of
//! `scripts/oracle/dump_long.py` in `testdata/oracle/long`. It leaves its
//! prompts there in `needle.json`, for splash-m1 to answer
//! (`scripts/oracle/ask_needle.py`).

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::needle::{Case, Chat};
use serde_json::json;
use splash_metal::Device;
use splash_model::qwen4::graph::Model;

const CASES: [Case; 4] = [(131_072, 10), (131_072, 50), (131_072, 90), (524_288, 50)];

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn a_fact_is_found_in_a_long_haystack() {
    let file = common::m6();
    let device = Device::new().unwrap();
    let chat = Chat {
        metadata: &file.header().metadata,
        set: "long",
        variables: json!({"enable_thinking": false}),
        answer: "",
        frame: 160,
    };
    chat.check(&device, || Model::load(&device, &file).unwrap(), &CASES);
}
