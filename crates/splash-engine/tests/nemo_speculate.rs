//! Decoding on NemoChonk with its draft: greedy, the tokens it leaves without;
//! drawn, the same for the same seed; and how fast each comes.
//!
//! Run: `SPLASH_RUST_NEMO_GGUF=<path> SPLASH_RUST_NEMO_DRAFT=<folder> cargo
//! test -p splash-engine --release --test nemo_speculate -- --ignored
//! --nocapture`, with the files of `scripts/oracle/dump_nemo.py` (`tokens` and
//! `decode`) in `testdata/oracle/nemo`. For a first answer in about a minute:
//! `SPLASH_RUST_TEXTS=chat`, the texts with this in their names.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::drawn::check_drawn;
use common::{COUNT, Run, Text, compare, mean};
use splash_metal::Device;

/// Tokens of the long prompts: the first is passed over the 2,048 from which
/// the sparse layers select their keys.
const LONG: [usize; 3] = [2_000, 4_096, 8_192];

/// Beginnings of the oracle's long text, which its engine does not go on from.
fn long_texts() -> Vec<Text> {
    let ids = common::long_ids("nemo/long");
    let text = |length: usize| Text {
        name: format!("long_{length}"),
        prompt: ids[..length].to_vec(),
        after: Vec::new(),
    };
    LONG.map(text).into()
}

#[test]
#[ignore = "needs NemoChonk's GGUF and its draft (SPLASH_RUST_NEMO_GGUF, SPLASH_RUST_NEMO_DRAFT)"]
fn a_draft_leaves_the_tokens_as_they_are() {
    let device = Device::new().unwrap();
    let file = common::nemo();
    let model = common::load_nemo(&device, &file);
    let draft = common::nemo_draft(&device, &file, &model);
    let part = std::env::var("SPLASH_RUST_TEXTS").unwrap_or_default();
    let short = common::teacher_of("nemo/decode").into_iter();
    let mut short: Vec<Text> = short.map(|(text, _)| text).collect();
    let mut long = long_texts();
    for texts in [&mut short, &mut long] {
        texts.retain(|text| text.name.contains(&part));
    }
    let mut changed = Vec::new();
    for (name, texts) in [("short", &short), ("long", &long)] {
        let compared = texts
            .iter()
            .map(|text| compare(&device, &model, &draft, text, COUNT));
        let (runs, parted): (Vec<Run>, Vec<_>) = compared.unzip();
        if !runs.is_empty() {
            println!("mean of the {name} texts: {}", mean(&runs));
        }
        changed.extend(parted.into_iter().flatten());
    }
    assert!(changed.is_empty(), "the draft changes {changed:?}");
    if !short.is_empty() {
        check_drawn(&device, &model, &draft, &short, COUNT);
    }
}
