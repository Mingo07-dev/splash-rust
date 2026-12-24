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

use std::ops::ControlFlow;
use std::path::Path;
use std::time::Instant;

use common::{Text, shared};
use splash_engine::decode::{Sequence, generate};
use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_model::draft::Draft;
use splash_model::qwen4::dimensions::DEFAULT_SAMPLING;
use splash_model::qwen4::graph::Model;
use splash_model::sampling::Sampling;
use splash_model::selection::RowMode;

/// Tokens after each prompt.
const COUNT: usize = 257;

/// The likeliest token once those before it count.
const PENALIZED: Sampling = Sampling {
    repetition: 1.1,
    frequency: 0.2,
    ..Sampling::GREEDY
};

/// What a run left.
struct Run {
    tokens: Vec<u32>,
    /// Tokens a second after the first.
    speed: f64,
    /// Tokens a step after the prompt.
    a_step: f64,
}

fn run(mut sequence: Sequence<'_>, prompt: &[u32]) -> Run {
    let (mut tokens, mut steps, mut first) = (Vec::new(), 0, None);
    let feed = |tokens: &[u32]| {
        steps += 1;
        sequence.feed(tokens)
    };
    let emit = |token| {
        first.get_or_insert_with(Instant::now);
        tokens.push(token);
        ControlFlow::Continue(())
    };
    generate(prompt, COUNT, &[], feed, emit).unwrap();
    let later = (tokens.len() - 1) as f64;
    Run {
        speed: later / first.unwrap().elapsed().as_secs_f64(),
        a_step: later / f64::from(steps - 1),
        tokens,
    }
}

/// splash-m1's streams may part from both at near ties: its rows round with
/// their neighbours. That is only reported.
#[test]
#[ignore = "needs the M6 GGUF and its draft (SPLASH_RUST_M6_GGUF, SPLASH_RUST_DRAFT)"]
fn a_draft_leaves_the_tokens_as_they_are() {
    let path = std::env::var("SPLASH_RUST_M6_GGUF").expect("set SPLASH_RUST_M6_GGUF");
    let folder = std::env::var("SPLASH_RUST_DRAFT").expect("set SPLASH_RUST_DRAFT");
    let file = GgufFile::open(&path).expect("the M6 GGUF opens");
    let device = Device::new().unwrap();
    let mut model = Model::load(&device, &file).unwrap();
    model.mode = RowMode::Independent;
    let draft = Draft::load(&device, Path::new(&folder), &model).unwrap();
    let check = |text: Text| {
        let Text {
            name,
            prompt,
            after,
        } = text;
        let room = (prompt.len() + COUNT) as u32;
        let sequence = || Sequence::new(&device, &model, room).unwrap();
        let plain = run(sequence(), &prompt);
        let drafted = run(sequence().with_draft(&draft).unwrap(), &prompt);
        println!(
            "{name}: {:.1} tokens/s, {:.2} a step (without {:.1}); splash-m1's first {} of {}",
            drafted.speed,
            drafted.a_step,
            plain.speed,
            shared(&drafted.tokens, &after),
            after.len().min(COUNT),
        );
        let same = shared(&drafted.tokens, &plain.tokens);
        let parts = (same < COUNT).then(|| format!("{name} after {same} tokens"));
        (drafted, parts)
    };
    let texts = common::teacher().into_iter().map(|(text, _)| check(text));
    let (runs, mut parted): (Vec<Run>, Vec<_>) = texts.unzip();
    let mean = |of: fn(&Run) -> f64| runs.iter().map(of).sum::<f64>() / runs.len() as f64;
    println!(
        "mean of the short texts: {:.1} tokens/s, {:.2} a step",
        mean(|run| run.speed),
        mean(|run| run.a_step)
    );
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
fn check_sampling<'a>(sequence: impl Fn(&[u32], Sampling, bool) -> Sequence<'a>) {
    let texts: Vec<Text> = common::teacher()
        .into_iter()
        .map(|(text, _)| text)
        .collect();
    let drawn = |text: &Text| run(sequence(&text.prompt, DEFAULT_SAMPLING, true), &text.prompt);
    let runs: Vec<Run> = texts.iter().map(drawn).collect();
    for (text, run) in texts.iter().zip(&runs) {
        let (speed, a_step) = (run.speed, run.a_step);
        println!(
            "{} drawn: {speed:.1} tokens/s, {a_step:.2} a step",
            text.name
        );
    }
    let mean = |of: fn(&Run) -> f64| runs.iter().map(of).sum::<f64>() / runs.len() as f64;
    println!(
        "mean of the drawn: {:.1} tokens/s, {:.2} a step",
        mean(|run| run.speed),
        mean(|run| run.a_step)
    );
    for (text, run) in texts.iter().zip(&runs).step_by(7) {
        assert_eq!(drawn(text).tokens, run.tokens, "{} drawn again", text.name);
    }
    for Text { name, prompt, .. } in texts.iter().step_by(7) {
        let [plain, drafted] =
            [false, true].map(|draft| run(sequence(prompt, PENALIZED, draft), prompt));
        assert_eq!(drafted.tokens, plain.tokens, "{name} with penalties");
    }
}
