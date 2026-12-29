//! Compares the prompts the server makes for NemoChonk with those of iansltx's
//! engine, which are Mistral's own (`scripts/oracle/dump_nemo.py tokens`).
//!
//! Run with:
//! SPLASH_RUST_NEMO_GGUF=<path> cargo test -p splash-server --test nemo_oracle -- --ignored

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use common::{FakeEngine, config, post, start};
use serde_json::{Value, json};
use splash_server::{Chat, ChatFormat, Log};
use splash_tokenizer::{ChatTemplate, Tokenizer};

#[test]
#[ignore = "needs a NemoChonk GGUF file and the oracle dump"]
fn a_chats_prompt_is_mistrals() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/oracle/nemo/tokenizer/expected.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!(
            "{}: {err}; run scripts/oracle/dump_nemo.py tokens",
            path.display()
        )
    });
    let expected: Value = serde_json::from_str(&text).expect("expected.json must be valid JSON");

    let gguf = std::env::var_os("SPLASH_RUST_NEMO_GGUF")
        .expect("SPLASH_RUST_NEMO_GGUF must point to the model");
    let file = splash_gguf::GgufFile::open(PathBuf::from(gguf)).expect("the GGUF file must open");
    let metadata = &file.header().metadata;
    let chat = Chat::new(
        ChatFormat::NemoChonk,
        Tokenizer::from_metadata(metadata).expect("the metadata must build a tokenizer"),
        ChatTemplate::from_metadata(metadata).expect("the template must compile"),
    );
    let engine = Arc::new(FakeEngine::default());
    let address = start(config(), chat, engine.clone(), Log::new(std::io::sink()));

    let chats = expected["chats"].as_array().expect("chats");
    for case in chats {
        let name = case["name"].as_str().expect("a name");
        let mut body = json!({});
        for field in ["messages", "tools", "enable_thinking", "reasoning_effort"] {
            if let Some(value) = case.get(field) {
                body[field] = value.clone();
            }
        }
        let answer = post(address, "/apply-template", &body);
        assert_eq!(answer.status, 200, "{name}: {}", answer.body);
        assert_eq!(answer.json()["prompt"], case["prompt"], "prompt of {name}");
        // The engine has no answer: its job is all that is wanted.
        post(address, "/v1/chat/completions", &body);
        assert_eq!(
            json!(engine.job().prompt),
            case["tokens"],
            "tokens of {name}"
        );
    }
    println!("{} chats", chats.len());
}
