//! Prompts with pictures on Muse Glimmer: greedy answers against splash-m1's,
//! with the draft and without, and a sequence that goes on from a prompt with
//! the same pictures and not from one with others.
//!
//! Run: `SPLASH_RUST_GLIMMER_GGUF=<path> SPLASH_RUST_GLIMMER_MMPROJ=<path>
//! SPLASH_RUST_GLIMMER_DRAFT=<folder> cargo test -p splash-engine --release
//! --test glimmer_pictures -- --ignored --nocapture --test-threads=1`, with the
//! files of `scripts/oracle/dump_vision.py` in `testdata/oracle/glimmer/vision`
//! and those of `scripts/oracle/dump_long.py --family glimmer` in
//! `testdata/oracle/glimmer/long`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::ops::ControlFlow;

use common::pictures::{Case, Oracle, Tower};
use common::{shared, streams};
use splash_engine::decode::{Sequence, generate};
use splash_engine::picture::{Encoder, Picture};
use splash_metal::{Buffer, CommandGraph, Device};
use splash_model::glimmer::graph::Model;
use splash_model::ops::MAX_PROMPT_ROWS;
use splash_model::sampling::Sampling;
use splash_model::target::{DraftTarget, PictureRows, TargetModel, TargetScratch, TargetStates};

/// Tokens after a prompt, at least: the draft's are compared past short answers.
const COUNT: usize = 48;
/// How far splash-m1's token lies below ours at most, where they part.
const NEAR_TIE: f32 = 0.15;
/// Tokens of a prompt by when a copy is kept on the way.
const COPIED: usize = 8192;
/// Tokens of text before a prompt, for a copy that ends inside its picture.
const BEFORE: usize = 7900;

/// The greedy tokens after a prompt of which `sequence` holds `held` tokens.
fn ask(
    sequence: &mut Sequence<'_, Model<'_>>,
    prompt: &[u32],
    pictures: &[Picture],
    held: usize,
    count: usize,
) -> Vec<u32> {
    let resumed = sequence.resume_with_pictures(prompt, pictures.to_vec(), Sampling::GREEDY, 0);
    assert_eq!(resumed.unwrap(), held, "tokens held");
    let mut tokens = Vec::new();
    let emit = |token| {
        tokens.push(token);
        ControlFlow::Continue(())
    };
    let feed = |fed: &[u32]| sequence.feed(fed);
    generate(&prompt[held..], count, &[], feed, emit).unwrap();
    tokens
}

/// The logits after the prompt of `case` and `tokens`.
fn logits(device: &Device, model: &Model, tower: &Tower, case: &Case, tokens: &[u32]) -> Vec<f32> {
    let ids = [&case.prompt, tokens].concat();
    let rows = |picture: &Picture| {
        let rows = tower.encode(device, picture, &|| false).unwrap();
        (picture.offset, rows.unwrap())
    };
    let pictures: Vec<(usize, Buffer)> = case.pictures.iter().map(rows).collect();
    let row = model.sizes().hidden as usize * size_of::<u16>();
    let count = ids.len() as u32;
    let scratch = model.scratch(device, 1, MAX_PROMPT_ROWS, count).unwrap();
    let mut states = TargetModel::states(model, device, 1, count).unwrap();
    for (number, ids) in ids.chunks(MAX_PROMPT_ROWS as usize).enumerate() {
        let start = number * MAX_PROMPT_ROWS as usize;
        let part = |(offset, rows): &(usize, Buffer)| {
            let end = (offset + rows.len() / row).min(start + ids.len());
            let first = start.max(*offset);
            (first < end).then(|| PictureRows {
                first: (first - start) as u32,
                count: (end - first) as u32,
                rows: rows
                    .view((first - offset) * row, (end - first) * row)
                    .unwrap(),
            })
        };
        let pictures: Vec<_> = pictures.iter().filter_map(part).collect();
        let step = model.prompt(device, &mut states, 0, ids, &pictures);
        let step = step.unwrap();
        let mut graph = CommandGraph::new();
        model.decode(&mut graph, &step, &scratch).unwrap();
        device.run(&graph).unwrap();
        states.keep_prompt(&step);
    }
    let bytes = model.sizes().vocabulary as usize * size_of::<f32>();
    scratch.logits().view(0, bytes).unwrap().read().unwrap()
}

/// Where the greedy `tokens` after the prompt of `case` leave splash-m1's: after
/// how many, and what each chose there.
fn parting(case: &Case, tokens: &[u32]) -> Option<(usize, u32, u32)> {
    let same = shared(tokens, &case.answer);
    let stops = <Model as TargetModel>::STOP_TOKENS;
    let ours = tokens[same];
    match case.answer.get(same) {
        Some(&served) => Some((same, ours, served)),
        None if stops.contains(&ours) => None,
        None => Some((same, ours, stops[0])),
    }
}

#[test]
#[ignore = "needs Glimmer's GGUF, projector and draft (SPLASH_RUST_GLIMMER_GGUF, SPLASH_RUST_GLIMMER_MMPROJ, SPLASH_RUST_GLIMMER_DRAFT)"]
fn pictures_are_answered_as_splash_m1_does() {
    let file = common::glimmer();
    let device = Device::new().unwrap();
    let model = common::load_glimmer(&device, &file);
    let draft = common::glimmer_draft(&device, &file, &model);
    let tower = Tower::load(&device);
    let allocated = || device.allocated_size() as f64 / 1e9;
    println!("{:.2} GB allocated before the prompts", allocated());
    let (mut changed, mut parted) = (Vec::new(), Vec::new());
    for case in Oracle::read().cases() {
        let Case {
            name,
            prompt,
            pictures,
            answer,
        } = &case;
        let count = (answer.len() + 1).max(COUNT);
        let new = || {
            let room = (prompt.len() + count) as u32;
            Sequence::new(&device, &model, room)
                .unwrap()
                .with_encoder(&tower)
        };
        let plain = ask(&mut new(), prompt, pictures, 0, count);
        let mut drafted = new().with_draft(&draft).unwrap();
        let drafted = ask(&mut drafted, prompt, pictures, 0, count);
        if drafted != plain {
            changed.push(format!("{name} after {}", shared(&drafted, &plain)));
        }
        let length = answer.len();
        let Some((same, ours, served)) = parting(&case, &plain) else {
            println!("{name}: all {length} tokens");
            continue;
        };
        let logits = logits(&device, &model, &tower, &case, &plain[..same]);
        let behind = logits[ours as usize] - logits[served as usize];
        println!("{name}: {same} of {length} tokens, then {served} is {behind} behind {ours}");
        if behind.abs() > NEAR_TIE {
            parted.push(name.clone());
        }
    }
    println!("{:.2} GB after them", allocated());
    assert!(changed.is_empty(), "the draft changes {changed:?}");
    assert!(parted.is_empty(), "no near ties: {parted:?}");
}

/// The prompts of `cases` after `text`, as one.
fn joined(text: &[u32], cases: &[&Case]) -> (Vec<u32>, Vec<Picture>) {
    let (mut prompt, mut pictures) = (text.to_vec(), Vec::new());
    for case in cases {
        let moved = case.pictures.iter().cloned().map(|mut picture| {
            picture.offset += prompt.len();
            picture
        });
        pictures.extend(moved);
        prompt.extend(&case.prompt);
    }
    (prompt, pictures)
}

#[test]
#[ignore = "needs Glimmer's GGUF, projector and draft (SPLASH_RUST_GLIMMER_GGUF, SPLASH_RUST_GLIMMER_MMPROJ, SPLASH_RUST_GLIMMER_DRAFT)"]
fn a_prompt_goes_on_from_the_same_pictures_alone() {
    let file = common::glimmer();
    let device = Device::new().unwrap();
    let model = common::load_glimmer(&device, &file);
    let draft = common::glimmer_draft(&device, &file, &model);
    let tower = Tower::load(&device);
    let oracle = Oracle::read();
    let [exact, photo, two] = ["exact", "photo420", "two"].map(|name| oracle.case(name));
    let text = &streams("glimmer/long").pop().expect("long texts").prompt[..BEFORE];
    let (long, pictures) = joined(text, &[&photo, &exact]);
    let new = || {
        let empty = Sequence::new(&device, &model, (long.len() + 4 * COUNT) as u32);
        let empty = empty.unwrap().with_encoder(&tower);
        empty.with_draft(&draft).unwrap()
    };
    let read = |used: &mut _, prompt: &[u32], pictures: &[Picture], held| {
        let tokens = ask(used, prompt, pictures, held, COUNT);
        (tokens, tower.encoded())
    };
    // As the next turn has it: the answer, and some more.
    let turn = |prompt: &[u32], answer: &[u32]| [prompt, answer, &text[..COUNT]].concat();
    let mut used = new();

    let first = read(&mut used, &exact.prompt, &exact.pictures, 0);
    assert_eq!(first.1, 1);
    let next = turn(&exact.prompt, &first.0);
    let (_, encoded) = read(&mut used, &next, &exact.pictures, exact.prompt.len());
    assert_eq!(encoded, 0, "the next turn");
    // Another picture of the same size, for the same ids.
    let other = [oracle.picture("uneven", exact.pictures[0].offset)];
    let got = read(&mut used, &next, &other, 0);
    assert_eq!(got, read(&mut new(), &next, &other, 0), "another picture");

    // A client that leaves while the first of two is encoded, as it is again.
    used.forget_prompt();
    used.resume_with_pictures(&two.prompt, two.pictures, Sampling::GREEDY, 0)
        .unwrap();
    let gone = || tower.has_encoded();
    assert!(used.feed_unless(&two.prompt, &gone).unwrap().is_empty());
    assert_eq!(tower.encoded(), 1, "a client that left");
    let got = read(&mut used, &exact.prompt, &exact.pictures, 0);
    assert_eq!(got, (first.0, 0), "after a client that left, seen before");

    // Its copy on the way ends inside the first picture.
    let span = pictures[0].offset..pictures[0].offset + pictures[0].grid.tokens() as usize;
    assert!(span.contains(&COPIED));
    let first = read(&mut used, &long, &pictures, 0);
    assert_eq!(first.1, 1, "the second was seen before");
    let got = read(&mut used, &long, &pictures, COPIED);
    assert_eq!(got, (first.0.clone(), 0), "the same prompt");
    let next = turn(&long, &first.0);
    let (_, encoded) = read(&mut used, &next, &pictures, long.len());
    assert_eq!(encoded, 0, "the next turn of the long one");
    let mut others = pictures.clone();
    others[1] = oracle.picture("uneven", pictures[1].offset);
    let got = read(&mut used, &long, &others, COPIED);
    let want = read(&mut new(), &long, &others, 0);
    assert_eq!((got.0, got.1, want.1), (want.0, 1, 2), "another second");
    // The copy is no use with another first picture.
    others[0].digest[0] ^= 1;
    let held = used.resume_with_pictures(&long, others, Sampling::GREEDY, 0);
    assert_eq!(held.unwrap(), 0, "another first picture");
}
