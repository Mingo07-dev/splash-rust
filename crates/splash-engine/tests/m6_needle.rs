//! One fact in a haystack of up to 512K tokens, asked for after it.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-engine --release
//! --test m6_needle -- --ignored --nocapture`, with the ids of
//! `scripts/oracle/dump_long.py` in `testdata/oracle/long`. It leaves its
//! prompts there in `needle.json`, for splash-m1 to answer
//! (`scripts/oracle/ask_needle.py`).

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::ops::ControlFlow;
use std::time::Instant;

use serde_json::{Value, json};
use splash_engine::decode::{Sequence, generate};
use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_model::qwen4::dimensions::STOP_TOKENS;
use splash_model::qwen4::graph::Model;
use splash_tokenizer::{ChatTemplate, RenderOptions, Tokenizer};

/// Tokens of a prompt and its answer, and where in the haystack the fact is,
/// in percent.
const CASES: [(usize, usize); 4] = [(131_072, 10), (131_072, 50), (131_072, 90), (524_288, 50)];
const ANSWER: usize = 32;
/// Room for the chat's turns, the fact and the question.
const FRAME: usize = 160;
const CODE: &str = "748215";
const FACT: &str = "The access code of the lighthouse at Porto Vento is 748215.";
const QUESTION: &str = "What is the access code of the lighthouse at Porto Vento? \
                        Answer with the code only.";
const FOLDER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/oracle/long");

/// `text` with the fact as a paragraph of its own, `depth` percent into it.
fn hide(text: &str, depth: usize) -> String {
    let from = text.floor_char_boundary(text.len() * depth / 100);
    let paragraph = text[from..].find("\n\n").expect("a paragraph ends") + from;
    let (before, after) = text.split_at(paragraph);
    format!("{before}\n\n{FACT}{after}")
}

/// The chat that asks for the fact after `haystack`, without thinking.
fn ask(template: &ChatTemplate, haystack: &str) -> String {
    let content = format!("{haystack}\n\n{QUESTION}");
    let messages = json!([{"role": "user", "content": content}]);
    let Value::Object(kwargs) = json!({"enable_thinking": false}) else {
        unreachable!("an object")
    };
    let options = RenderOptions {
        add_generation_prompt: true,
        tools: None,
        kwargs,
    };
    template.render(&messages, &options).unwrap()
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn a_fact_is_found_in_a_long_haystack() {
    let path = std::env::var("SPLASH_RUST_M6_GGUF").expect("set SPLASH_RUST_M6_GGUF");
    let file = GgufFile::open(&path).expect("the M6 GGUF opens");
    let metadata = &file.header().metadata;
    let tokenizer = Tokenizer::from_metadata(metadata).unwrap();
    let template = ChatTemplate::from_metadata(metadata).unwrap();
    let bytes = std::fs::read(format!("{FOLDER}/ids.u32")).expect("the ids of dump_long.py");
    let ids = bytes.as_chunks().0.iter().map(|&id| u32::from_le_bytes(id));
    let ids: Vec<u32> = ids.collect();
    let prompts = CASES.map(|(context, depth)| {
        let room = context - ANSWER;
        let haystack = tokenizer.decode(&ids[..room - FRAME], true);
        assert!(!haystack.contains(CODE), "the haystack has the code");
        let prompt = tokenizer.encode(&ask(&template, &hide(&haystack, depth)), true);
        assert!(prompt.len() <= room, "{} tokens", prompt.len());
        assert!(prompt.len() > room - FRAME, "{} tokens", prompt.len());
        prompt
    });
    let named = CASES.iter().zip(&prompts).map(
        |((context, depth), ids)| json!({"context": context, "depth": depth, "code": CODE, "ids": ids}),
    );
    let named: Vec<Value> = named.collect();
    std::fs::write(
        format!("{FOLDER}/needle.json"),
        serde_json::to_string(&named).unwrap(),
    )
    .unwrap();

    let device = Device::new().unwrap();
    let model = Model::load(&device, &file).unwrap();
    let mut answers = Vec::new();
    for ((context, depth), prompt) in CASES.iter().zip(&prompts) {
        let mut sequence = Sequence::new(&device, &model, *context as u32).unwrap();
        let mut got = Vec::new();
        let start = Instant::now();
        let feed = |tokens: &[u32]| sequence.feed(tokens);
        let emit = |token| {
            got.push(token);
            ControlFlow::Continue(())
        };
        generate(prompt, ANSWER, &STOP_TOKENS, feed, emit).unwrap();
        let answer = tokenizer.decode(&got, true);
        println!(
            "depth {depth} %: {} tokens, {answer:?} in {:.0?}, {:.1} GB allocated",
            prompt.len(),
            start.elapsed(),
            device.allocated_size() as f64 / 1e9,
        );
        answers.push(answer);
    }
    for ((context, depth), answer) in CASES.iter().zip(&answers) {
        assert!(
            answer.contains(CODE),
            "{context} tokens, {depth} %: {answer:?}"
        );
    }
}
