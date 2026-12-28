//! Compares `/tokenize` and `/apply-template` with splash-m1's answers to the
//! same requests (`scripts/oracle/dump_tokens.py`), and checks what the model's
//! template lets the engine use again.
//!
//! Run with:
//! SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-server --test m6_oracle -- --ignored

mod common;

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use common::{FakeEngine, config, post, start};
use serde_json::{Value, json};
use splash_server::{Chat, ChatFormat, Log};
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
        ChatFormat::Qwen4,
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

/// The engine reads only what is new after the prompt before: this holds if a
/// chat's next prompt begins with it, token by token.
#[test]
#[ignore = "needs a Qwen4 GGUF file"]
fn a_chats_next_prompt_begins_with_the_one_before() {
    let engine = Arc::new(FakeEngine::default());
    let address = start(config(), model(), engine, Log::new(std::io::sink()));
    let tokens = |messages: &[Value], thinking: bool| -> Vec<Value> {
        let body = json!({
            "messages": messages,
            "tools": [{"type": "function", "function": {"name": "time", "parameters": {
                "type": "object", "properties": {"city": {"type": "string"}}}}}],
            "chat_template_kwargs": {"enable_thinking": thinking},
        });
        let prompt = answer(address, "/apply-template", &body)["prompt"].clone();
        let tokens = answer(address, "/tokenize", &json!({"content": prompt}))["tokens"].clone();
        tokens.as_array().expect("tokens").clone()
    };
    let call = json!([{"id": "1", "type": "function",
        "function": {"name": "time", "arguments": "{\"city\": \"Rome\"}"}}]);
    let calls = json!({"role": "assistant", "content": "", "tool_calls": call});
    let mut thought = calls.clone();
    thought["reasoning_content"] = json!("Look it up.");
    // A client may leave out what the model thought.
    for (thinking, calls) in [(false, &calls), (true, &calls), (true, &thought)] {
        let chat = [
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "user", "content": "What time is it in Rome?"}),
            calls.clone(),
            json!({"role": "tool", "tool_call_id": "1", "content": "12:30"}),
            json!({"role": "assistant", "content": "Half past twelve."}),
            json!({"role": "user", "content": "And in Paris?"}),
        ];
        // What each answer was asked with: all that is said before it.
        let prompts = [2, 4, 6].map(|said| tokens(&chat[..said], thinking));
        for pair in prompts.windows(2) {
            let (before, next) = (&pair[0], &pair[1]);
            let same = before.iter().zip(next).take_while(|(b, n)| b == n);
            let (same, all) = (same.count(), before.len());
            println!("thinking {thinking}: {same} of {all}");
            assert_eq!(same, all, "thinking {thinking}, {}", chat[2]);
        }
    }
}
