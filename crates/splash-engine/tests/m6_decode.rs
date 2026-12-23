//! Greedy decoding on M6's weights, against the tokens of upstream's
//! teacher-logits tool.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-engine --release
//! --test m6_decode -- --ignored`, with the files of
//! `scripts/oracle/dump_teacher_logits.py` in `testdata/oracle/decode/teacher`.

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
        let room = (text.prompt.len() + want.len()) as u32;
        let mut sequence = Sequence::new(&device, &model, room).unwrap();
        let mut got = Vec::new();
        let feed = |tokens: &[u32]| sequence.feed(tokens);
        let finish = generate(&text.prompt, want.len(), &[], feed, |t| got.push(t)).unwrap();
        assert_eq!(finish, Finish::Length);
        let same = got.iter().zip(want).take_while(|(g, w)| g == w).count();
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
}
