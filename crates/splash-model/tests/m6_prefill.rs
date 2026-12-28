//! How fast a prompt goes in, at 2K to 128K tokens. A measurement: only the
//! commands' success is checked, since the speed depends on the machine.
//!
//! Run, with nothing else on the GPU: `SPLASH_RUST_M6_GGUF=<path> cargo test
//! -p splash-model --release --test m6_prefill -- --ignored --nocapture`,
//! with the ids of `scripts/oracle/dump_long.py` in `testdata/oracle/long`.
//! `scripts/oracle/time_prefill.py` times splash-m1 on the same ids.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::time::Duration;

use common::prefill::prefill;
use common::{M6, oracle_ids};
use splash_model::ops::MAX_PROMPT_ROWS;
use splash_model::qwen4::graph::Model;

/// Tokens of a prompt, and how many times it is timed.
const RUNS: [(usize, usize); 4] = [(2048, 5), (8192, 3), (32_768, 2), (131_072, 2)];
/// Commands of a printed stretch: 16K tokens.
const STRETCH: usize = 8;

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn prompts_of_2k_to_128k_tokens_are_timed() {
    let m6 = M6::open();
    let model = Model::load(&m6.device, &m6.file).unwrap();
    let ids = oracle_ids(131_072);
    let time = |tokens: usize| prefill(&m6.device, &model, &ids[..tokens], MAX_PROMPT_ROWS);
    // The first command pages the weights in.
    time(64);
    for (tokens, runs) in RUNS {
        for _ in 0..runs {
            let run = time(tokens);
            run.print(tokens);
            for (number, steps) in run.steps.chunks(STRETCH).enumerate() {
                let gpu: Vec<u128> = steps.iter().map(Duration::as_millis).collect();
                println!("  from {}: {gpu:?} ms", number * STRETCH * tokens.min(2048));
            }
        }
    }
}
