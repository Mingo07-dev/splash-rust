//! Greedy decoding on M6 with its draft: the tokens it leaves without, and how
//! fast each comes.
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
use splash_model::qwen4::graph::Model;
use splash_model::selection::RowMode;

/// Tokens after each prompt.
const COUNT: usize = 257;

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
}
