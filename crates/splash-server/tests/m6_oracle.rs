//! Compares `/tokenize` and `/apply-template` with splash-m1's answers to the
//! same requests (`scripts/oracle/dump_tokens.py`).
//!
//! Run with:
//! SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-server --test m6_oracle -- --ignored

mod common;

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use common::{FakeEngine, config, post, start};
use serde_json::{Value, json};
use splash_server::{Chat, Log};
use splash_tokenizer::{ChatTemplate, Tokenizer};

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
fn model() -> Chat {
    let path = std::env::var_os("SPLASH_RUST_M6_GGUF")
        .unwrap_or_else(|| panic!("SPLASH_RUST_M6_GGUF must point to a Qwen4 GGUF file"));
    let file = splash_gguf::GgufFile::open(PathBuf::from(path)).expect("the GGUF file must open");
    let metadata = &file.header().metadata;
    Chat::new(
        Tokenizer::from_metadata(metadata).expect("the metadata must build a tokenizer"),
        ChatTemplate::from_metadata(metadata).expect("the template must compile"),
    )
}

fn answer(address: SocketAddr, path: &str, body: &Value) -> Value {
    let answer = post(address, path, body);
    assert_eq!(answer.status, 200, "{path}: {}", answer.body);
    answer.json()
}

#[test]
#[ignore = "needs a Qwen4 GGUF file and the oracle dump"]
fn the_routes_answer_as_splash_m1() {
    let expected = expected();
    let engine = Arc::new(FakeEngine::default());
    let address = start(config(), model(), engine, Log::new(std::io::sink()));
    let tokens = |content: &Value| {
        let body = json!({"content": content});
        answer(address, "/tokenize", &body)["tokens"].clone()
    };
    let texts = expected["texts"].as_array().expect("texts");
    for entry in texts {
        assert_eq!(
            tokens(&entry["text"]),
            entry["tokens"],
            "{:?}",
            entry["text"]
        );
    }
    let chats = expected["chats"].as_array().expect("chats");
    for case in chats {
        let mut body = json!({
            "messages": case["messages"],
            "add_generation_prompt": case["add_generation_prompt"],
            "chat_template_kwargs": {"enable_thinking": case["enable_thinking"]},
        });
        if let Some(tools) = case.get("tools") {
            body["tools"] = tools.clone();
        }
        let prompt = answer(address, "/apply-template", &body)["prompt"].clone();
        assert_eq!(prompt, case["prompt"], "prompt of {}", case["name"]);
        assert_eq!(
            tokens(&prompt),
            case["tokens"],
            "tokens of {}",
            case["name"]
        );
    }
    println!("{} texts, {} chats", texts.len(), chats.len());
}
