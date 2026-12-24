//! One sequence used again on M6, against a new one for each prompt.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> SPLASH_RUST_DRAFT=<folder> cargo test
//! -p splash-engine --release --test m6_restart -- --ignored --nocapture`,
//! with the files of `scripts/oracle/dump_teacher_logits.py` in
//! `testdata/oracle/decode/teacher` and those of `scripts/oracle/dump_long.py`
//! in `testdata/oracle/long`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::cell::Cell;
use std::ops::ControlFlow;
use std::path::Path;

use splash_engine::decode::{Sequence, generate};
use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_model::draft::Draft;
use splash_model::qwen4::dimensions::DEFAULT_SAMPLING;
use splash_model::qwen4::graph::Model;
use splash_model::sampling::Sampling;
use splash_model::selection::RowMode;

/// Tokens after each prompt.
const COUNT: usize = 64;
const SEED: u64 = 7;

fn decode(sequence: &mut Sequence<'_>, prompt: &[u32]) -> Vec<u32> {
    let mut tokens = Vec::new();
    let feed = |fed: &[u32]| sequence.feed(fed);
    let emit = |token| {
        tokens.push(token);
        ControlFlow::Continue(())
    };
    generate(prompt, COUNT, &[], feed, emit).unwrap();
    tokens
}

/// Has `prompt` cancelled after its first step.
fn give_up(sequence: &mut Sequence<'_>, prompt: &[u32]) {
    let asked = Cell::new(0);
    let cancelled = || asked.replace(asked.get() + 1) > 0;
    let chosen = sequence.feed_unless(prompt, &cancelled).unwrap();
    assert!(chosen.is_empty(), "the prompt was read to its end");
}

/// All in one test: two would load the model twice at once.
#[test]
#[ignore = "needs the M6 GGUF and its draft (SPLASH_RUST_M6_GGUF, SPLASH_RUST_DRAFT)"]
fn a_restarted_sequence_chooses_a_new_ones_tokens() {
    let path = std::env::var("SPLASH_RUST_M6_GGUF").expect("set SPLASH_RUST_M6_GGUF");
    let folder = std::env::var("SPLASH_RUST_DRAFT").expect("set SPLASH_RUST_DRAFT");
    let file = GgufFile::open(&path).expect("the M6 GGUF opens");
    let device = Device::new().unwrap();
    let mut model = Model::load(&device, &file).unwrap();
    model.mode = RowMode::Independent;
    let draft = Draft::load(&device, Path::new(&folder), &model).unwrap();

    let long = &common::long()[0].prompt;
    let texts = common::teacher();
    let [first, second] = [&texts[0].0.prompt, &texts[1].0.prompt];
    let room = (long.len() + COUNT) as u32;
    let empty = || Sequence::new(&device, &model, room).unwrap();

    for drafted in [false, true] {
        let new = || match drafted {
            true => empty().with_draft(&draft).unwrap(),
            false => empty(),
        };
        let mut used = new();
        let check = |used: &mut Sequence<'_>, prompt: &[u32], when: &str| {
            used.restart(Sampling::GREEDY, 0).unwrap();
            let want = decode(&mut new(), prompt);
            let same = common::shared(&decode(used, prompt), &want);
            println!("{when}, draft {drafted}: {same} of {COUNT} tokens");
            assert_eq!(same, COUNT, "{when}, draft {drafted}");
        };
        decode(&mut used, long);
        check(&mut used, first, "after a finished job");
        used.restart(Sampling::GREEDY, 0).unwrap();
        give_up(&mut used, long);
        check(&mut used, second, "after a cancelled prompt");
        // Not a prompt's step: a draft guesses with nothing read before.
        check(&mut used, &first[..1], "a single token after a job");
        check(&mut used, long, "a long prompt after a job");

        used.restart(DEFAULT_SAMPLING, SEED).unwrap();
        let sampled = empty().with_sampling(DEFAULT_SAMPLING, SEED).unwrap();
        let mut sampled = match drafted {
            true => sampled.with_draft(&draft).unwrap(),
            false => sampled,
        };
        let want = decode(&mut sampled, second);
        assert_eq!(decode(&mut used, second), want, "sampled, draft {drafted}");
        check(&mut used, second, "after a sampled job");
    }
}
