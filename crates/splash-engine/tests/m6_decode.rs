//! Greedy decoding on M6's weights, against the tokens of upstream's
//! teacher-logits tool.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-engine --release
//! --test m6_decode -- --ignored`, with the files of
//! `scripts/oracle/dump_teacher_logits.py` in `testdata/oracle/decode/teacher`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use serde_json::Value;
use splash_engine::decode::{Finish, Sequence, generate};
use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_model::qwen4::graph::Model;

/// A text of the oracle: its prompt's tokens and those after them.
fn oracle(name: &str) -> (Vec<u32>, Vec<u32>) {
    let folder = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/oracle/decode/teacher"
    );
    let text = std::fs::read_to_string(format!("{folder}/{name}.json")).expect(name);
    let value: Value = serde_json::from_str(&text).unwrap();
    let ids = value["ids"].as_array().unwrap().iter();
    let mut prompt: Vec<u32> = ids.map(|id| id.as_u64().unwrap() as u32).collect();
    let after = prompt.split_off(value["prompt_len"].as_u64().unwrap() as usize);
    (prompt, after)
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn a_free_run_leaves_the_oracles_tokens() {
    let path = std::env::var("SPLASH_RUST_M6_GGUF").expect("set SPLASH_RUST_M6_GGUF");
    let file = GgufFile::open(&path).expect("the M6 GGUF opens");
    let device = Device::new().unwrap();
    let model = Model::load(&device, &file).unwrap();
    let (prompt, want) = oracle("text_count");
    let room = (prompt.len() + want.len()) as u32;
    let mut sequence = Sequence::new(&device, &model, room).unwrap();
    let mut got = Vec::new();
    let feed = |tokens: &[u32]| sequence.feed(tokens);
    let finish = generate(&prompt, want.len(), &[], feed, |t| got.push(t)).unwrap();
    assert_eq!(finish, Finish::Length);
    let same = got.iter().zip(&want).take_while(|(g, w)| g == w).count();
    assert_eq!(same, want.len(), "the tokens that match");
}
