//! Compares Muse Glimmer's tokenizer and chat template with splash-m1's own
//! output (1.9.1-m1.1).
//!
//! Run with:
//! SPLASH_RUST_GLIMMER_GGUF=<path> cargo test -p splash-tokenizer --test glimmer_oracle -- --ignored

mod common;

use common::Oracle;
use serde_json::json;

/// What splash-m1 writes after the prompt of a chat that must not reason, for
/// which the template has no switch; not with tools, one of which the model may
/// address instead.
const ANSWERS_THE_USER: &str = " to=user<|message|>";

/// Rendered by splash-m1 with the user's tags kept as they are, which is the
/// server's work and not the template's.
const SERVER_ONLY: &str = "spelled_tags";

fn oracle() -> Oracle {
    Oracle::open("SPLASH_RUST_GLIMMER_GGUF", "glimmer/tokenizer")
}

#[test]
#[ignore = "needs a Muse Glimmer GGUF file and the oracle dump"]
fn texts_match_splash_m1() {
    oracle().check_texts();
}

#[test]
#[ignore = "needs a Muse Glimmer GGUF file and the oracle dump"]
fn chats_match_splash_m1() {
    let oracle = oracle();
    for case in oracle
        .chats()
        .iter()
        .filter(|case| case["name"] != SERVER_ONLY)
    {
        let mut options = common::options(case);
        let variables = oracle.expected["template_kwargs"].as_object();
        options.kwargs = variables.expect("an object").clone();
        let thinks = case["enable_thinking"] == json!(true);
        let effort = if thinks {
            case.get("reasoning_effort").cloned()
        } else {
            Some(json!("low"))
        };
        if let Some(effort) = effort {
            options.kwargs.insert("reasoning_effort".to_owned(), effort);
        }
        let answers = !thinks && options.add_generation_prompt && options.tools.is_none();
        let added = if answers { ANSWERS_THE_USER } else { "" };
        oracle.check_chat(case, &options, added);
    }
}
