//! Greedy decoding on M6's weights, against the tokens of upstream's
//! teacher-logits tool.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-engine --release
//! --test m6_decode -- --ignored`, with the files of
//! `scripts/oracle/dump_teacher_logits.py` in `testdata/oracle/decode/teacher`
//! and the streams of `scripts/oracle/dump_long.py` in `testdata/oracle/long`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::ops::ControlFlow;

use common::{Text, shared};
use serde_json::Value;
use splash_engine::decode::{Finish, Sequence, generate};
use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_model::qwen4::graph::Model;

/// The tool's best tokens and their logits, the best first, for each token
/// splash-m1 served.
struct Best(Vec<Vec<(u32, f64)>>);

impl Best {
    fn read(file: &Value) -> Self {
        let list = |v: &Value| v.as_array().unwrap().clone();
        let pair = |v: &Value| (v[0].as_u64().unwrap() as u32, v[1].as_f64().unwrap());
        let rows = list(&file["rows_data"]);
        let rows = rows
            .iter()
            .map(|row| list(&row["top"]).iter().map(pair).collect());
        Self(rows.collect())
    }

    /// How far below the tool's best token `token` lies at `row`.
    fn behind(&self, row: usize, token: u32) -> String {
        let top = &self.0[row];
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
    let emit = |token| {
        got.push(token);
        ControlFlow::Continue(())
    };
    let finish = generate(prompt, count, &[], feed, emit).unwrap();
    assert_eq!(finish, Finish::Length);
    got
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
    let mut counted = false;
    for (text, file) in common::teacher() {
        let Text {
            name,
            prompt,
            after: want,
        } = &text;
        let best = Best::read(&file);
        let got = free_run(&device, &model, prompt, want.len());
        let same = shared(&got, want);
        let count = want.len();
        if same == count {
            println!("{name}: all {count} tokens");
        } else {
            let ours = best.behind(same, got[same]);
            let theirs = best.behind(same, want[same]);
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
    // Where the long ones part is only reported, as for the short texts.
    for Text {
        name,
        prompt,
        after,
    } in common::long()
    {
        let got = free_run(&device, &model, &prompt, after.len());
        let same = shared(&got, &after);
        println!("{name}: {same} of {} tokens", after.len());
    }
}
