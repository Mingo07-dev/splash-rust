//! One fact in a haystack of up to 512K tokens, asked for after it: the most
//! memory that NemoChonk takes.
//!
//! Run: `SPLASH_RUST_NEMO_GGUF=<path> SPLASH_RUST_NEMO_DRAFT=<folder> cargo test -p splash-engine --release
//! --test nemo_needle -- --ignored --nocapture --test-threads=1 <test>`, with the
//! ids of `scripts/oracle/dump_nemo.py tokens` in `testdata/oracle/nemo/long`,
//! where it leaves its prompts in `needle.json`. `/usr/bin/time -l` around the
//! test's binary says the peak.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::needle::{Case, Chat};
use serde_json::json;
use splash_metal::Device;

#[test]
#[ignore = "needs NemoChonk's GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn a_fact_is_found_in_a_long_haystack() {
    find(&[(32_768, 50), (131_072, 50)]);
}

/// The second prompt goes on from a copy of what it shares with the first.
#[test]
#[ignore = "needs NemoChonk's GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn a_fact_is_found_in_512k_tokens() {
    find(&[(262_144, 50), (524_288, 25)]);
}

#[test]
#[ignore = "needs NemoChonk's GGUF and its draft (SPLASH_RUST_NEMO_GGUF, SPLASH_RUST_NEMO_DRAFT)"]
fn a_fact_is_found_in_512k_tokens_with_the_draft() {
    find_drafted(&[(262_144, 50), (524_288, 25)], true);
}

fn find(cases: &[Case]) {
    find_drafted(cases, false);
}

fn find_drafted(cases: &[Case], drafted: bool) {
    let file = common::nemo();
    let device = Device::new().unwrap();
    let chat = Chat {
        metadata: &file.header().metadata,
        set: "nemo/long",
        variables: json!({"reasoning_effort": "low"}),
        answer: "[THINK][/THINK]",
        frame: 320,
    };
    let load = || common::load_nemo(&device, &file);
    let draft = |model: &_| drafted.then(|| common::nemo_draft(&device, &file, model));
    chat.check_drafted(&device, load, draft, cases);
}
