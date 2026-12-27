//! Decoding on Muse Glimmer with its draft: greedy, the tokens it leaves
//! without; drawn, the same for the same seed; and how fast each comes.
//!
//! Run: `SPLASH_RUST_GLIMMER_GGUF=<path> SPLASH_RUST_GLIMMER_DRAFT=<folder>
//! cargo test -p splash-engine --release --test glimmer_speculate -- --ignored
//! --nocapture`, with the files of `scripts/oracle/dump_teacher_logits.py
//! --family glimmer` in `testdata/oracle/glimmer/decode/teacher` and those of
//! `scripts/oracle/dump_long.py --family glimmer` in
//! `testdata/oracle/glimmer/long`. For a first answer in about a minute:
//! `SPLASH_RUST_TEXTS=chat_s SPLASH_RUST_TOKENS=65`, the texts with this in
//! their names and the tokens after them.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::drawn::check_drawn;
use common::{COUNT, Run, Text, compare, mean};
use splash_metal::Device;

/// Tokens before a decoding that passes the end of the sliding layers' ring,
/// at 5,120.
const BEFORE_THE_END: usize = 5000;

/// The texts of `all` that `SPLASH_RUST_TEXTS`, if set, is in the name of.
fn asked(mut all: Vec<Text>) -> Vec<Text> {
    let part = std::env::var("SPLASH_RUST_TEXTS").unwrap_or_default();
    all.retain(|text| text.name.contains(&part));
    all
}

fn short_texts() -> Vec<Text> {
    let texts = common::teacher_of("glimmer/decode").into_iter();
    texts.map(|(text, _)| text).collect()
}

/// Those of 4K and 8K tokens, and one whose decoding passes the ring's end.
fn long_texts() -> Vec<Text> {
    let mut texts = common::streams("glimmer/long");
    let longest = texts.last().expect("long texts");
    texts.push(Text {
        name: "ring_end".to_owned(),
        prompt: longest.prompt[..BEFORE_THE_END].to_vec(),
        after: Vec::new(),
    });
    texts
}

#[test]
#[ignore = "needs Glimmer's GGUF and its draft (SPLASH_RUST_GLIMMER_GGUF, SPLASH_RUST_GLIMMER_DRAFT)"]
fn a_draft_leaves_the_tokens_as_they_are() {
    let device = Device::new().unwrap();
    let file = common::glimmer();
    let model = common::load_glimmer(&device, &file);
    let draft = common::glimmer_draft(&device, &file, &model);
    let count = std::env::var("SPLASH_RUST_TOKENS");
    let count = count.map_or(COUNT, |count| count.parse().expect("a number of tokens"));
    let mut changed = Vec::new();
    for (name, texts) in [("short", short_texts()), ("long", long_texts())] {
        let texts = asked(texts);
        let compared = texts
            .iter()
            .map(|text| compare(&device, &model, &draft, text, count));
        let (runs, parted): (Vec<Run>, Vec<_>) = compared.unzip();
        if !runs.is_empty() {
            println!("mean of the {name} texts: {}", mean(&runs));
        }
        changed.extend(parted.into_iter().flatten());
    }
    assert!(changed.is_empty(), "the draft changes {changed:?}");
    let texts = asked(short_texts());
    if !texts.is_empty() {
        check_drawn(&device, &model, &draft, &texts, count);
    }
}
