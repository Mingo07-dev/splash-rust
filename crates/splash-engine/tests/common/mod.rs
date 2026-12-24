//! The oracle's texts, for the tests that decode them.

#![allow(dead_code, reason = "each test file uses a part of this")]

use serde_json::Value;

const FOLDER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/oracle");

/// A prompt, and the tokens splash-m1 served after it.
pub struct Text {
    pub name: String,
    pub prompt: Vec<u32>,
    pub after: Vec<u32>,
}

/// The texts of `scripts/oracle/dump_teacher_logits.py` by name, each with its
/// whole file.
pub fn teacher() -> Vec<(Text, Value)> {
    let folder = format!("{FOLDER}/decode/teacher");
    let entries = std::fs::read_dir(folder).expect("the oracle's texts");
    let mut paths: Vec<_> = entries.map(|entry| entry.unwrap().path()).collect();
    paths.retain(|path| !path.ends_with("summary.json"));
    paths.sort();
    assert!(!paths.is_empty(), "no texts");
    let text = |path: std::path::PathBuf| {
        let file = std::fs::read_to_string(&path).unwrap();
        let value: Value = serde_json::from_str(&file).unwrap();
        let mut prompt = ids(&value["ids"]);
        let after = prompt.split_off(value["prompt_len"].as_u64().unwrap() as usize);
        let name = path.file_stem().unwrap().to_str().unwrap().to_owned();
        let text = Text {
            name,
            prompt,
            after,
        };
        (text, value)
    };
    paths.into_iter().map(text).collect()
}

/// The texts of `scripts/oracle/dump_long.py`, whose rows all select their
/// blocks.
pub fn long() -> Vec<Text> {
    let path = format!("{FOLDER}/long/streams.json");
    let text = std::fs::read_to_string(path).expect("the long streams");
    let value: Value = serde_json::from_str(&text).unwrap();
    let streams = value["streams"].as_array().unwrap();
    assert!(!streams.is_empty(), "no long streams");
    let text = |stream: &Value| Text {
        name: stream["name"].as_str().unwrap().to_owned(),
        prompt: ids(&stream["prompt_tokens"]),
        after: ids(&stream["tokens"]),
    };
    streams.iter().map(text).collect()
}

fn ids(list: &Value) -> Vec<u32> {
    serde_json::from_value(list.clone()).unwrap()
}

/// How many tokens two streams share before they part.
pub fn shared(got: &[u32], want: &[u32]) -> usize {
    got.iter().zip(want).take_while(|(g, w)| g == w).count()
}
