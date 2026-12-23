//! Greedy decoding on M6's weights, against the tokens of upstream's
//! teacher-logits tool.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-engine --release
//! --test m6_decode -- --ignored`, with the files of
//! `scripts/oracle/dump_teacher_logits.py` in `testdata/oracle/decode/teacher`
//! and the streams of `scripts/oracle/dump_long.py` in `testdata/oracle/long`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::path::{Path, PathBuf};

use serde_json::Value;
use splash_engine::decode::{Finish, Sequence, generate};
use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_model::qwen4::graph::Model;

/// A text of the oracle.
struct Teacher {
    prompt: Vec<u32>,
    /// The tokens splash-m1 served after the prompt.
    after: Vec<u32>,
    /// For each of them the tool's best tokens and their logits, the best
    /// first.
    top: Vec<Vec<(u32, f64)>>,
}

impl Teacher {
    fn read(path: &Path) -> Self {
        let text = std::fs::read_to_string(path).unwrap();
        let value: Value = serde_json::from_str(&text).unwrap();
        let id = |v: &Value| v.as_u64().unwrap() as u32;
        let list = |v: &Value| v.as_array().unwrap().clone();
        let pair = |v: &Value| (id(&v[0]), v[1].as_f64().unwrap());
        let mut prompt: Vec<u32> = list(&value["ids"]).iter().map(id).collect();
        let after = prompt.split_off(id(&value["prompt_len"]) as usize);
        let rows = list(&value["rows_data"]);
        let top = rows
            .iter()
            .map(|row| list(&row["top"]).iter().map(pair).collect());
        Self {
            prompt,
            after,
            top: top.collect(),
        }
    }

    /// How far below the tool's best token `token` lies at `row`.
    fn behind(&self, row: usize, token: u32) -> String {
        let top = &self.top[row];
        match top.iter().find(|t| t.0 == token) {
            Some(found) => format!("{:.2}", top[0].1 - found.1),
            None => format!("over {:.2}", top[0].1 - top[top.len() - 1].1),
        }
    }
}

/// The `count` likeliest tokens after `prompt`, one row a step.
fn free_run(device: &Device, model: &Model, prompt: &[u32], count: usize) -> Vec<u32> {
    let room = (prompt.len() + count) as u32;
    let mut sequence = Sequence::new(device, model, room).unwrap();
    let mut got = Vec::new();
    let feed = |tokens: &[u32]| sequence.feed(tokens);
    let finish = generate(prompt, count, &[], feed, |t| got.push(t)).unwrap();
    assert_eq!(finish, Finish::Length);
    got
}

/// How many tokens two streams share before they part.
fn shared(got: &[u32], want: &[u32]) -> usize {
    got.iter().zip(want).take_while(|(g, w)| g == w).count()
}

/// splash-m1's streams after the long prompts, whose rows all select their
/// blocks. Where the two part is only reported, as for the short texts.
fn long_free_runs(device: &Device, model: &Model) {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/oracle/long/streams.json"
    );
    let text = std::fs::read_to_string(path).expect("the long streams");
    let value: Value = serde_json::from_str(&text).unwrap();
    let ids = |v: &Value| -> Vec<u32> { serde_json::from_value(v.clone()).unwrap() };
    let streams = value["streams"].as_array().unwrap();
    assert!(!streams.is_empty(), "no long streams");
    for stream in streams {
        let want = ids(&stream["tokens"]);
        let prompt = ids(&stream["prompt_tokens"]);
        let got = free_run(device, model, &prompt, want.len());
        let same = shared(&got, &want);
        println!("{}: {same} of {} tokens", stream["name"], want.len());
    }
}

/// Runs every text freely, one row a step. splash-m1 decodes in the larger
/// steps of its draft, which round otherwise, so where the two part is
/// reported and only a text without near ties must match to its end.
#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn free_runs_leave_the_oracles_tokens() {
    let path = std::env::var("SPLASH_RUST_M6_GGUF").expect("set SPLASH_RUST_M6_GGUF");
    let file = GgufFile::open(&path).expect("the M6 GGUF opens");
    let device = Device::new().unwrap();
    let model = Model::load(&device, &file).unwrap();
    let folder = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/oracle/decode/teacher"
    );
    let entries = std::fs::read_dir(folder).expect("the oracle's texts");
    let mut paths: Vec<PathBuf> = entries.map(|entry| entry.unwrap().path()).collect();
    paths.retain(|path| !path.ends_with("summary.json"));
    paths.sort();
    let mut counted = false;
    for path in paths {
        let name = path.file_stem().unwrap().to_str().unwrap();
        let text = Teacher::read(&path);
        let want = &text.after;
        let got = free_run(&device, &model, &text.prompt, want.len());
        let same = shared(&got, want);
        let count = want.len();
        if same == count {
            println!("{name}: all {count} tokens");
        } else {
            let ours = text.behind(same, got[same]);
            let theirs = text.behind(same, want[same]);
            println!(
                "{name}: {same} of {count} tokens; behind the tool's best: ours {ours}, splash-m1's {theirs}"
            );
        }
        if name == "text_count" {
            assert_eq!(same, count, "{name}: the tokens that match");
            counted = true;
        }
    }
    assert!(counted, "text_count is missing");
    long_free_runs(&device, &model);
}
