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

use common::{COUNT, Run, Text, compare, mean};
use splash_engine::decode::Sequence;
use splash_metal::Device;
use splash_model::qwen4::dimensions::DEFAULT_SAMPLING;
use splash_model::qwen4::graph::Model;
use splash_model::sampling::Sampling;

/// The likeliest token once those before it count.
const PENALIZED: Sampling = Sampling {
    repetition: 1.1,
    frequency: 0.2,
    ..Sampling::GREEDY
};

#[test]
#[ignore = "needs the M6 GGUF and its draft (SPLASH_RUST_M6_GGUF, SPLASH_RUST_DRAFT)"]
fn a_draft_leaves_the_tokens_as_they_are() {
    let device = Device::new().unwrap();
    let file = common::m6();
    let (model, draft) = common::load(&device, &file);
    let check = |text: Text| compare(&device, &model, &draft, &text, COUNT);
    let texts = common::teacher().into_iter().map(|(text, _)| check(text));
    let (runs, mut parted): (Vec<Run>, Vec<_>) = texts.unzip();
    println!("mean of the short texts: {}", mean(&runs));
    parted.extend(common::long().into_iter().map(|text| check(text).1));
    let parted: Vec<String> = parted.into_iter().flatten().collect();
    assert!(parted.is_empty(), "the draft changes {parted:?}");
    check_sampling(|prompt, sampling, drafted| {
        let sequence = Sequence::new(&device, &model, (prompt.len() + COUNT) as u32).unwrap();
        let sequence = sequence.with_sampling(sampling, 1).unwrap();
        match drafted {
            true => sequence.with_draft(&draft).unwrap(),
            false => sequence,
        }
    });
}

/// `sequence` makes one for a prompt with a sampling, and with the draft or
/// without.
fn check_sampling<'a>(sequence: impl Fn(&[u32], Sampling, bool) -> Sequence<'a, Model<'a>>) {
    let texts: Vec<Text> = common::teacher()
        .into_iter()
        .map(|(text, _)| text)
        .collect();
    let run = |prompt: &[u32], sampling, drafted| {
        common::run(sequence(prompt, sampling, drafted), prompt, COUNT)
    };
    let drawn = |text: &Text| run(&text.prompt, DEFAULT_SAMPLING, true);
    let runs: Vec<Run> = texts.iter().map(drawn).collect();
    for (text, run) in texts.iter().zip(&runs) {
        let (speed, a_step) = (run.speed, run.a_step);
        println!(
            "{} drawn: {speed:.1} tokens/s, {a_step:.2} a step",
            text.name
        );
    }
    println!("mean of the drawn: {}", mean(&runs));
    for (text, run) in texts.iter().zip(&runs).step_by(7) {
        assert_eq!(drawn(text).tokens, run.tokens, "{} drawn again", text.name);
    }
    for Text { name, prompt, .. } in texts.iter().step_by(7) {
        let [plain, drafted] = [false, true].map(|draft| run(prompt, PENALIZED, draft));
        assert_eq!(drafted.tokens, plain.tokens, "{name} with penalties");
    }
}
