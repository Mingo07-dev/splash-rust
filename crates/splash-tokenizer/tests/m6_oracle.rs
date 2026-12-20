//! Compares the tokenizer and the chat template with splash-m1's own output.
//!
//! The reference comes from `scripts/oracle/dump_tokens.py`, which sends
//! `scripts/oracle/tokenizer_prompts.json` to splash-m1's `/tokenize` and
//! `/apply-template` and writes `testdata/oracle/tokenizer/expected.json`.
//!
//! Run with:
//! SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-tokenizer --test m6_oracle -- --ignored

use std::path::{Path, PathBuf};

use serde_json::{Map, Value};
use splash_tokenizer::{ChatTemplate, RenderOptions, Tokenizer};

/// The reference file written by the oracle script.
fn expected() -> Value {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/oracle/tokenizer/expected.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!(
            "{}: {err}; run scripts/oracle/dump_tokens.py",
            path.display()
        )
    });
    serde_json::from_str(&text).expect("expected.json must be valid JSON")
}

/// The tokenizer and chat template of the GGUF file named by `SPLASH_RUST_M6_GGUF`.
fn model() -> (Tokenizer, ChatTemplate) {
    let path = std::env::var_os("SPLASH_RUST_M6_GGUF")
        .unwrap_or_else(|| panic!("SPLASH_RUST_M6_GGUF must point to a Qwen4 GGUF file"));
    let file = splash_gguf::GgufFile::open(PathBuf::from(path)).expect("the GGUF file must open");
    let metadata = &file.header().metadata;
    (
        Tokenizer::from_metadata(metadata).expect("the metadata must build a tokenizer"),
        ChatTemplate::from_metadata(metadata).expect("the template must compile"),
    )
}

/// The token ids of a reference entry.
fn ids(entry: &Value) -> Vec<u32> {
    entry["tokens"]
        .as_array()
        .expect("tokens must be an array")
        .iter()
        .map(|id| u32::try_from(id.as_u64().expect("token ids are integers")).expect("ids fit u32"))
        .collect()
}

/// Every text encodes to splash-m1's ids and decodes back to itself.
#[test]
#[ignore = "needs a Qwen4 GGUF file and the oracle dump"]
fn texts_match_splash_m1() {
    let (tokenizer, _) = model();
    let expected = expected();
    let texts = expected["texts"]
        .as_array()
        .expect("texts must be an array");
    let mut failures = Vec::new();
    for entry in texts {
        let text = entry["text"].as_str().expect("text must be a string");
        let want = ids(entry);
        let got = tokenizer.encode(text, true);
        if got != want {
            failures.push(format!("{text:?}\n  want {want:?}\n  got  {got:?}"));
        }
        assert_eq!(tokenizer.decode(&want, false), text, "decode of {text:?}");
    }
    assert!(
        failures.is_empty(),
        "{} of {} texts differ:\n{}",
        failures.len(),
        texts.len(),
        failures.join("\n")
    );
}

/// Every chat renders to splash-m1's prompt, and the prompt to its ids.
#[test]
#[ignore = "needs a Qwen4 GGUF file and the oracle dump"]
fn chats_match_splash_m1() {
    let (tokenizer, template) = model();
    let expected = expected();
    let chats = expected["chats"]
        .as_array()
        .expect("chats must be an array");
    for case in chats {
        let name = case["name"].as_str().expect("name must be a string");
        let mut kwargs = Map::new();
        kwargs.insert(
            "enable_thinking".to_owned(),
            case["enable_thinking"].clone(),
        );
        let options = RenderOptions {
            add_generation_prompt: case["add_generation_prompt"].as_bool().expect("a boolean"),
            tools: case.get("tools").cloned(),
            kwargs,
        };
        let prompt = template
            .render(&case["messages"], &options)
            .expect("the chat must render");
        assert_eq!(
            prompt,
            case["prompt"].as_str().expect("a string"),
            "prompt of {name}"
        );
        assert_eq!(
            tokenizer.encode(&prompt, true),
            ids(case),
            "tokens of {name}"
        );
    }
}
