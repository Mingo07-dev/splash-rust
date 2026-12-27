//! One sequence used again on M6, against a new one for each prompt, also
//! where it goes on from a copy of its states.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> SPLASH_RUST_DRAFT=<folder> cargo test
//! -p splash-engine --release --test m6_resume -- --ignored --nocapture`,
//! with the files of `scripts/oracle/dump_teacher_logits.py` in
//! `testdata/oracle/decode/teacher` and those of `scripts/oracle/dump_long.py`
//! in `testdata/oracle/long`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::cell::Cell;
use std::ops::ControlFlow;
use std::path::Path;
use std::time::Instant;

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
/// A prompt's tokens by when a copy is kept on the way.
const COPIED: usize = 8192;

/// The tokens chosen after the `rest` of a prompt, all that `sequence` lacks of
/// it, and in how many calls.
fn decode(sequence: &mut Sequence<'_, Model<'_>>, rest: &[u32]) -> (Vec<u32>, usize) {
    let (mut tokens, mut calls) = (Vec::new(), 0);
    let feed = |fed: &[u32]| {
        calls += 1;
        sequence.feed(fed)
    };
    let emit = |token| {
        tokens.push(token);
        ControlFlow::Continue(())
    };
    generate(rest, COUNT, &[], feed, emit).unwrap();
    (tokens, calls)
}

/// Goes on to `prompt` from its first `cached` tokens.
fn resume(
    sequence: &mut Sequence<'_, Model<'_>>,
    prompt: &[u32],
    sampling: Sampling,
    cached: usize,
) {
    let start = Instant::now();
    assert_eq!(sequence.resume(prompt, sampling, SEED).unwrap(), cached);
    println!("resumed in {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
}

/// Has `prompt` cancelled before its step `steps`, from 0 on.
fn give_up(sequence: &mut Sequence<'_, Model<'_>>, prompt: &[u32], steps: u32) {
    let asked = Cell::new(0);
    let cancelled = || asked.replace(asked.get() + 1) == steps;
    let chosen = sequence.feed_unless(prompt, &cancelled).unwrap();
    assert!(chosen.is_empty(), "the prompt was read to its end");
}

/// All in one test: two would load the model twice at once.
#[test]
#[ignore = "needs the M6 GGUF and its draft (SPLASH_RUST_M6_GGUF, SPLASH_RUST_DRAFT)"]
fn a_used_sequence_chooses_a_new_ones_tokens() {
    let path = std::env::var("SPLASH_RUST_M6_GGUF").expect("set SPLASH_RUST_M6_GGUF");
    let folder = std::env::var("SPLASH_RUST_DRAFT").expect("set SPLASH_RUST_DRAFT");
    let file = GgufFile::open(&path).expect("the M6 GGUF opens");
    let device = Device::new().unwrap();
    let mut model = Model::load(&device, &file).unwrap();
    model.mode = RowMode::Independent;
    let draft = Draft::load(&device, Path::new(&folder), &file, &model).unwrap();

    for drafted in [false, true] {
        println!("draft {drafted}");
        let new = |room: usize, sampling| {
            let empty = Sequence::new(&device, &model, room as u32).unwrap();
            let empty = empty.with_sampling(sampling, SEED).unwrap();
            match drafted {
                true => empty.with_draft(&draft).unwrap(),
                false => empty,
            }
        };
        other_prompts(&new);
        // Its draws tell a draft that has lost something, too.
        if drafted {
            prompts_that_begin_alike(&new);
        }
    }
}

/// Prompts with nothing in common.
fn other_prompts<'a>(new: &impl Fn(usize, Sampling) -> Sequence<'a, Model<'a>>) {
    let long = &common::long()[0].prompt;
    let texts = common::teacher();
    let [first, second] = [&texts[0].0.prompt, &texts[1].0.prompt];
    let room = long.len() + COUNT;
    let mut used = new(room, Sampling::GREEDY);
    let check = |used: &mut Sequence<'_, Model<'_>>, prompt: &[u32], sampling, when: &str| {
        resume(used, prompt, sampling, 0);
        let want = decode(&mut new(room, sampling), prompt);
        assert_eq!(decode(used, prompt), want, "{when}");
    };
    decode(&mut used, long);
    check(&mut used, first, Sampling::GREEDY, "after a finished job");
    resume(&mut used, long, Sampling::GREEDY, 0);
    give_up(&mut used, long, 1);
    check(&mut used, second, Sampling::GREEDY, "after a cancelled one");
    // Not a prompt's step: a draft guesses with nothing read before.
    check(&mut used, &first[..1], Sampling::GREEDY, "a single token");
    check(&mut used, long, Sampling::GREEDY, "a long prompt");
    check(&mut used, second, DEFAULT_SAMPLING, "sampled");
    check(&mut used, first, Sampling::GREEDY, "after a sampled one");
}

/// Prompts that go on from a copy. One kept at the end of a step gives a new
/// sequence's very tokens; after a prompt's end the steps are others, and round
/// otherwise.
fn prompts_that_begin_alike<'a>(new: &impl Fn(usize, Sampling) -> Sequence<'a, Model<'a>>) {
    let texts = common::long();
    let whole = [&texts[1].prompt[..], &texts[0].prompt[..2500]].concat();
    let mut edited = whole.clone();
    edited[COPIED + 100..].reverse();
    // For the next turn: an answer, a message and another answer.
    let room = whole.len() + 3 * COUNT;
    let penalized = Sampling {
        repetition: 1.1,
        presence: 0.5,
        ..DEFAULT_SAMPLING
    };

    let mut used = new(room, penalized);
    let want = decode(&mut used, &whole);
    resume(&mut used, &whole, penalized, COPIED);
    assert_eq!(decode(&mut used, &whole[COPIED..]), want, "the same prompt");

    let want = decode(&mut new(room, penalized), &edited);
    resume(&mut used, &edited, penalized, COPIED);
    assert_eq!(decode(&mut used, &edited[COPIED..]), want, "an edited one");

    // One given up after the copy it begins with, and before its end.
    resume(&mut used, &whole, penalized, COPIED);
    give_up(&mut used, &whole[COPIED..], 1);
    resume(&mut used, &edited, penalized, COPIED);
    assert_eq!(decode(&mut used, &edited[COPIED..]), want, "after that");

    let (answer, _) = want;
    let next = [&edited[..], &answer[..], &whole[..COUNT]].concat();
    resume(&mut used, &next, Sampling::GREEDY, edited.len());
    let start = Instant::now();
    let (got, _) = decode(&mut used, &next[edited.len()..]);
    println!("a turn took {:.2} s", start.elapsed().as_secs_f64());
    let (want, _) = decode(&mut new(room, Sampling::GREEDY), &next);
    let same = common::shared(&got, &want);
    println!("after a turn: {same} of {COUNT} tokens as read at once");
    assert!(same > 0, "the next turn begins otherwise");
}
