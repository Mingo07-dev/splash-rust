//! One fact in a haystack of up to 512K tokens, asked for after it with the
//! draft: the most memory that Muse Glimmer takes.
//!
//! Run: `SPLASH_RUST_GLIMMER_GGUF=<path> SPLASH_RUST_GLIMMER_DRAFT=<folder>
//! cargo test -p splash-engine --release --test glimmer_needle -- --ignored
//! --nocapture --test-threads=1 <test>`, with the ids of
//! `scripts/oracle/dump_long.py --family glimmer` in
//! `testdata/oracle/glimmer/long`, where it leaves its prompts in `needle.json`.
//! `/usr/bin/time -l` around the test's binary says the peak.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::needle::{Case, Chat};
use serde_json::json;
use splash_metal::Device;

#[test]
#[ignore = "needs Glimmer's GGUF and its draft (SPLASH_RUST_GLIMMER_GGUF, SPLASH_RUST_GLIMMER_DRAFT)"]
fn a_fact_is_found_in_a_long_haystack() {
    find(&[(32_768, 50), (131_072, 50)]);
}

/// The second prompt goes on from a copy of what it shares with the first.
#[test]
#[ignore = "needs Glimmer's GGUF and its draft (SPLASH_RUST_GLIMMER_GGUF, SPLASH_RUST_GLIMMER_DRAFT)"]
fn a_fact_is_found_in_512k_tokens() {
    find(&[(262_144, 50), (524_288, 25)]);
}

fn find(cases: &[Case]) {
    let file = common::glimmer();
    let device = Device::new().unwrap();
    let chat = Chat {
        metadata: file.metadata(),
        set: "glimmer/long",
        variables: json!({"reasoning_effort": "low", "current_date": "2026-12-27"}),
        answer: " to=user<|message|>",
        frame: 320,
    };
    let load = || common::load_glimmer(&device, &file);
    let draft = |model: &_| Some(common::glimmer_draft(&device, model));
    chat.check_drafted(&device, load, draft, cases);
}
