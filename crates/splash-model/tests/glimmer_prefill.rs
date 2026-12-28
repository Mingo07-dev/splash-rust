//! How fast a prompt goes into Muse Glimmer in steps of several sizes, and
//! whether the logits after it are the same bits. The speed is a measurement:
//! only the commands' success is checked, since it depends on the machine. On an
//! M1 Max, steps of 2048, 1024 and 512 rows take in 107.4, 107.1 and 106.1
//! tokens/s of a prompt of 8K tokens, 101.2, 100.8 and 100.0 of one of 32K, and
//! each size rounds its own way: nearly every logit differs, by 0.22 at most.
//!
//! Run, with nothing else on the GPU: `SPLASH_RUST_GLIMMER_GGUF=<path> cargo
//! test -p splash-model --release --test glimmer_prefill -- --ignored
//! --nocapture --test-threads=1`, with the ids of `scripts/oracle/dump_long.py
//! --family glimmer` in `testdata/oracle/glimmer/long`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::glimmer::Glimmer;
use common::ids_of;
use common::prefill::prefill;
use splash_model::glimmer::graph::Model;
use splash_model::reference::argmax;

/// Rows of a prompt's steps.
const STEPS: [u32; 3] = [2048, 1024, 512];

/// Times a prompt of `tokens` tokens in steps of each size, `runs` times in
/// turn.
fn time(tokens: usize, runs: usize) {
    let glimmer = Glimmer::open();
    let device = &glimmer.device;
    let model = Model::load(device, &glimmer.file).unwrap();
    let ids = ids_of("glimmer/long", tokens);
    // The first command pages the weights in.
    prefill(device, &model, &ids[..64], 64);
    let mut first: Option<Vec<f32>> = None;
    for _ in 0..runs {
        for rows in STEPS {
            let run = prefill(device, &model, &ids, rows);
            print!("steps of {rows}, ");
            run.print(tokens);
            let longest = run.steps.iter().max().unwrap();
            println!("  the longest step {longest:.2?}");
            let want = first.get_or_insert_with(|| run.logits.clone());
            let pairs = want.iter().zip(&run.logits);
            let other = pairs.clone().filter(|(w, g)| w.to_bits() != g.to_bits());
            let most = pairs.clone().map(|(w, g)| (w - g).abs());
            println!(
                "  {} other logits, off by {} at most; best tokens {} and {}",
                other.count(),
                most.fold(0.0, f32::max),
                argmax(want),
                argmax(&run.logits),
            );
        }
    }
}

#[test]
#[ignore = "needs Glimmer's GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn a_prompt_of_8k_tokens_is_timed() {
    time(8192, 3);
}

#[test]
#[ignore = "needs Glimmer's GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn a_prompt_of_32k_tokens_is_timed() {
    time(32_768, 1);
}
