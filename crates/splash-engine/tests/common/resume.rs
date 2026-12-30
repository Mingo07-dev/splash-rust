//! One sequence used again, against a new one for each prompt, also where it
//! goes on from a copy of its states.

use std::cell::Cell;
use std::ops::ControlFlow;
use std::time::Instant;

use splash_engine::decode::{Sequence, generate};
use splash_model::sampling::Sampling;
use splash_model::target::TargetModel;

use super::{shared, streams, teacher_of};

/// Tokens after each prompt.
const COUNT: usize = 64;
pub const SEED: u64 = 7;
/// A prompt's tokens by when a copy is kept on the way.
const COPIED: usize = 8192;

/// The tokens chosen after the `rest` of a prompt, all that `sequence` lacks of
/// it, and in how many calls.
fn decode<M: TargetModel>(sequence: &mut Sequence<'_, M>, rest: &[u32]) -> (Vec<u32>, usize) {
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
fn resume<M: TargetModel>(
    sequence: &mut Sequence<'_, M>,
    prompt: &[u32],
    sampling: Sampling,
    cached: usize,
) {
    let start = Instant::now();
    assert_eq!(sequence.resume(prompt, sampling, SEED).unwrap(), cached);
    println!("resumed in {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
}

/// Has `prompt` cancelled when it asks for the time `last`, from 0 on: once
/// before each step and once before each part of it.
fn give_up<M: TargetModel>(sequence: &mut Sequence<'_, M>, prompt: &[u32], last: u32) {
    let asked = Cell::new(0);
    let cancelled = || asked.replace(asked.get() + 1) == last;
    let start = Instant::now();
    let chosen = sequence.feed_unless(prompt, &cancelled).unwrap();
    println!("given up after {:.1} s", start.elapsed().as_secs_f64());
    assert!(chosen.is_empty(), "the prompt was read to its end");
}

/// The oracle's prompts that the sequences read.
pub struct Prompts {
    short: [Vec<u32>; 2],
    /// Of more than one step, the second of [`COPIED`] tokens and more.
    long: [Vec<u32>; 2],
    /// Tokens of a prompt after those of its copy.
    rest: usize,
    /// When a client leaves, as [`give_up`] counts: within the first step and
    /// within the second.
    leaves: [u32; 2],
}

impl Prompts {
    /// Those in the oracle's sets of a family, whose names begin with `folder`.
    pub fn read(folder: &str, rest: usize, leaves: [u32; 2]) -> Self {
        let mut long = streams(&format!("{folder}long")).into_iter();
        let long = [(); 2].map(|()| long.next().unwrap().prompt);
        Self::with_long(folder, long, rest, leaves)
    }

    /// As [`Self::read`], with `long` prompts from elsewhere.
    pub fn with_long(folder: &str, long: [Vec<u32>; 2], rest: usize, leaves: [u32; 2]) -> Self {
        let mut short = teacher_of(&format!("{folder}decode")).into_iter();
        Self {
            short: [(); 2].map(|()| short.next().unwrap().0.prompt),
            long,
            rest,
            leaves,
        }
    }
}

/// Prompts with nothing in common.
pub fn other_prompts<'a, M: TargetModel + 'a>(
    prompts: &Prompts,
    new: &impl Fn(usize, Sampling) -> Sequence<'a, M>,
) {
    let long = &prompts.long[0];
    let [first, second] = &prompts.short;
    let room = long.len() + COUNT;
    let mut used = new(room, Sampling::GREEDY);
    let check = |used: &mut Sequence<'_, M>, prompt: &[u32], sampling, when: &str| {
        resume(used, prompt, sampling, 0);
        let want = decode(&mut new(room, sampling), prompt);
        assert_eq!(decode(used, prompt), want, "{when}");
    };
    decode(&mut used, long);
    check(&mut used, first, Sampling::GREEDY, "after a finished job");
    for last in prompts.leaves {
        resume(&mut used, long, Sampling::GREEDY, 0);
        give_up(&mut used, long, last);
    }
    check(&mut used, second, Sampling::GREEDY, "after a cancelled one");
    // Not a prompt's step: a draft guesses with nothing read before.
    check(&mut used, &first[..1], Sampling::GREEDY, "a single token");
    check(&mut used, long, Sampling::GREEDY, "a long prompt");
    check(&mut used, second, M::DEFAULT_SAMPLING, "sampled");
    check(&mut used, first, Sampling::GREEDY, "after a sampled one");
}

/// Prompts that go on from a copy. One kept at the end of a step gives a new
/// sequence's very tokens; after a prompt's end the steps are others, and round
/// otherwise.
pub fn prompts_that_begin_alike<'a, M: TargetModel + 'a>(
    prompts: &Prompts,
    new: &impl Fn(usize, Sampling) -> Sequence<'a, M>,
) {
    let [before, after] = [&prompts.long[1], &prompts.long[0]];
    let rest = after.iter().chain(before).take(prompts.rest);
    let whole: Vec<u32> = before.iter().chain(rest).copied().collect();
    let mut edited = whole.clone();
    edited[COPIED + 100..].reverse();
    // For the next turn: an answer, a message and another answer.
    let room = whole.len() + 3 * COUNT;
    let penalized = Sampling {
        repetition: 1.1,
        presence: 0.5,
        ..M::DEFAULT_SAMPLING
    };

    let mut used = new(room, penalized);
    let want = decode(&mut used, &whole);
    // A copy of a whole prompt leaves it nothing to read.
    let held = match M::OPENING {
        0 => COPIED,
        opening => whole.len() - opening,
    };
    resume(&mut used, &whole, penalized, held);
    assert_eq!(decode(&mut used, &whole[held..]), want, "the same prompt");

    let want = decode(&mut new(room, penalized), &edited);
    resume(&mut used, &edited, penalized, COPIED);
    assert_eq!(decode(&mut used, &edited[COPIED..]), want, "an edited one");

    // One given up after the copy it begins with, and before its end.
    for last in prompts.leaves {
        resume(&mut used, &whole, penalized, COPIED);
        give_up(&mut used, &whole[COPIED..], last);
    }
    resume(&mut used, &edited, penalized, COPIED);
    assert_eq!(decode(&mut used, &edited[COPIED..]), want, "after that");

    let (answer, _) = want;
    let next = [&edited[..], &answer[..], &whole[..COUNT]].concat();
    let held = edited.len() - M::OPENING;
    resume(&mut used, &next, Sampling::GREEDY, held);
    let start = Instant::now();
    let (got, _) = decode(&mut used, &next[held..]);
    println!("a turn took {:.2} s", start.elapsed().as_secs_f64());
    let (want, _) = decode(&mut new(room, Sampling::GREEDY), &next);
    let same = shared(&got, &want);
    println!("after a turn: {same} of {COUNT} tokens as read at once");
    assert!(same > 0, "the next turn begins otherwise");
}
