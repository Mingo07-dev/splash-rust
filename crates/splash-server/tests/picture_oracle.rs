//! Compares what the server makes of requests with pictures with splash-m1's:
//! the prompts and the refusals of the vision oracle.
//!
//! Run with:
//! SPLASH_RUST_GLIMMER_GGUF=<path> cargo test -p splash-server --test picture_oracle glimmer -- --ignored
//! and the same with SPLASH_RUST_M6_GGUF and qwen4. For NemoChonk, with
//! SPLASH_RUST_NEMO_GGUF and nemo, the prompts are those of Mistral's tokenizer
//! (`scripts/oracle/dump_nemo.py pictures`).

mod common;
#[path = "common/gguf.rs"]
mod gguf;
#[path = "common/vision.rs"]
mod vision;

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;

use common::{FakeEngine, config, post, start};
use serde_json::{Value, json};
use splash_image::Budget;
use splash_server::{Chat, ChatFormat, Log};
use vision::{Oracle, list, picture_part, text};

const CHAT: &str = "/v1/chat/completions";

fn glimmer_oracle() -> Oracle {
    Oracle::new("glimmer", json!({"current_date": "2026-12-27"}))
}

fn qwen4_oracle() -> Oracle {
    Oracle::new("qwen4", json!({}))
}

fn nemo_oracle() -> Oracle {
    Oracle::new("nemo", json!({}))
}

fn glimmer_chat() -> Chat {
    chat(ChatFormat::Glimmer, "SPLASH_RUST_GLIMMER_GGUF")
}

fn qwen4_chat() -> Chat {
    chat(ChatFormat::Qwen4, "SPLASH_RUST_M6_GGUF")
}

fn nemo_chat() -> Chat {
    chat(ChatFormat::NemoChonk, "SPLASH_RUST_NEMO_GGUF")
}

fn chat(format: ChatFormat, variable: &str) -> Chat {
    let (tokenizer, template) = gguf::model(variable);
    let chat = Chat::new(format, tokenizer, template);
    chat.with_pictures(Budget::default()).expect("its tokens")
}

/// A server with splash-m1's context, that sees.
fn serve(chat: Chat) -> (SocketAddr, Arc<FakeEngine>) {
    let engine = Arc::new(FakeEngine::with_context(131_072));
    let log = Log::new(std::io::sink());
    (start(config(), chat, engine.clone(), log), engine)
}

#[test]
#[ignore = "needs Muse Glimmer's GGUF file and the vision oracle"]
fn glimmer_prompts_are_those_of_splash_m1() {
    check_prompts(glimmer_chat(), &glimmer_oracle(), true);
}

#[test]
#[ignore = "needs a Qwen4 GGUF file and the vision oracle"]
fn qwen4_prompts_are_those_of_splash_m1() {
    check_prompts(qwen4_chat(), &qwen4_oracle(), true);
}

#[test]
#[ignore = "needs NemoChonk's GGUF file and the vision oracle"]
fn nemo_prompts_are_those_of_mistral() {
    check_prompts(nemo_chat(), &nemo_oracle(), false);
}

#[test]
#[ignore = "needs Muse Glimmer's GGUF file and the vision oracle"]
fn glimmer_refusals_are_those_of_splash_m1() {
    check_refusals(glimmer_chat(), &glimmer_oracle());
}

#[test]
#[ignore = "needs a Qwen4 GGUF file and the vision oracle"]
fn qwen4_refusals_are_those_of_splash_m1() {
    check_refusals(qwen4_chat(), &qwen4_oracle());
}

/// splash-m1 does not run the model, but what it refuses of Muse Glimmer's
/// requests is refused here in its words.
#[test]
#[ignore = "needs NemoChonk's GGUF file and the vision oracles"]
fn nemo_refusals_are_those_of_glimmers() {
    let mut answers = glimmer_oracle().json("errors.json");
    // Their grids have no least number of pixels to reach.
    let answers = answers.as_array_mut().expect("a list");
    answers.retain(|answer| !text(&answer["name"]).starts_with("strip"));
    // 43 of the largest pictures are the first that do not fit, 32 of Glimmer's.
    let full = answers
        .iter_mut()
        .find(|it| it["name"] == "fill_the_context");
    let message = &mut full.expect("its answer")["body"]["error"]["message"];
    *message = json!(text(message).replace(": 131072 tokens", ": 132397 tokens"));
    check_refused(nemo_chat(), &nemo_oracle(), answers);
}

/// With the digests of the pictures but where the oracle's fp32 pixels have
/// others, for they are ours but for their last bits.
fn check_prompts(chat: Chat, oracle: &Oracle, exact_pixels: bool) {
    let (address, engine) = serve(chat);
    let cases = oracle.json("cases.json");
    let digests: HashMap<&str, &str> = list(&cases["pictures"])
        .iter()
        .map(|picture| (text(&picture["name"]), text(&picture["digest"])))
        .collect();
    let prompts = oracle.json("prompts.json");
    for case in list(&prompts) {
        let name = text(&case["name"]);
        // The engine has no answer: its job is all that is wanted.
        post(address, CHAT, &oracle.request(case));
        let job = engine.job();
        assert_eq!(json!(job.prompt), case["ids"], "{name}");
        let digest = |bytes: [u8; 16]| {
            exact_pixels.then(|| bytes.map(|byte| format!("{byte:02x}")).concat())
        };
        let found = job.pictures.iter().map(|picture| {
            let image = &picture.image;
            (picture.offset, image.grid.tokens(), digest(image.digest))
        });
        let expected = list(&case["spans"]).iter().map(|span| {
            let number = |field: &str| span[field].as_u64().expect(field);
            let digest = exact_pixels.then(|| digests[text(&span["picture"])].to_owned());
            (number("offset") as usize, number("tokens") as u32, digest)
        });
        assert_eq!(
            found.collect::<Vec<_>>(),
            expected.collect::<Vec<_>>(),
            "{name}"
        );
    }
    assert_eq!(engine.job_count(), list(&prompts).len());
    println!("{} prompts", list(&prompts).len());
}

/// The message lists that splash-m1 refused, by the names of its answers.
fn refused(oracle: &Oracle) -> Vec<(String, Value)> {
    let ask = json!({"type": "text", "text": "What is this?"});
    let user = |parts: &[Value]| json!({"role": "user", "content": parts});
    let tiny = picture_part(&json!(oracle.picture_url("tiny")));
    let over = picture_part(&json!(oracle.picture_url("over")));
    let beside = |part: Value| json!([user(&[part, ask.clone()])]);

    let cases = oracle.json("cases.json");
    let bad = list(&cases["refused"]).iter();
    let bad = bad.filter(|case| case.get("error").is_some()).map(|case| {
        let part = picture_part(&json!(refused_url(oracle, case)));
        (text(&case["name"]).to_owned(), beside(part))
    });
    let mut refused: Vec<_> = bad.collect();
    let asked = user(std::slice::from_ref(&ask));
    let shown_by = |role: &str| json!({"role": role, "content": [tiny]});
    refused.extend(
        [
            ("system_picture", json!([shown_by("system"), asked])),
            (
                "assistant_picture",
                json!([asked, shown_by("assistant"), asked]),
            ),
            ("url_not_text", beside(picture_part(&json!(7)))),
            ("no_url", beside(json!({"type": "image_url"}))),
            (
                "unknown_part",
                beside(json!({"type": "picture", "picture": "x"})),
            ),
            (
                "sound_part",
                beside(json!({"type": "input_audio", "input_audio": {"data": ""}})),
            ),
            ("part_not_object", beside(json!("picture"))),
            ("too_many", json!([user(&vec![tiny.clone(); 1025])])),
            ("fill_the_context", json!([user(&vec![over; 43])])),
        ]
        .map(|(name, messages)| (name.to_owned(), messages)),
    );
    refused
}

/// The URL of a case that splash-m1 refused: a file, or a text made for it.
fn refused_url(oracle: &Oracle, case: &Value) -> String {
    if let Some(file) = case["file"].as_str() {
        return oracle.data_url(file);
    }
    if let Some(url) = case["url"].as_str() {
        return url.to_owned();
    }
    let letters = |count: usize, padding: usize| {
        let (letters, padding) = ("A".repeat(count), "=".repeat(padding));
        format!("data:image/png;base64,{letters}{padding}")
    };
    match case["zeros"].as_u64() {
        // Zero bytes are "A"s, padded as their number asks.
        Some(zeros) => {
            let zeros = zeros as usize;
            let padding = (3 - zeros % 3) % 3;
            letters(zeros.div_ceil(3) * 4 - padding, padding)
        }
        None => letters(case["letters"].as_u64().expect("letters") as usize, 0),
    }
}

fn check_refusals(chat: Chat, oracle: &Oracle) {
    check_refused(chat, oracle, list(&oracle.json("errors.json")));
}

/// What [`refused`] makes of an oracle, against `answers`.
fn check_refused(chat: Chat, oracle: &Oracle, answers: &[Value]) {
    let (address, engine) = serve(chat);
    let refused = refused(oracle);
    let names =
        |names: &mut dyn Iterator<Item = &str>| names.map(str::to_owned).collect::<Vec<_>>();
    assert_eq!(
        names(&mut refused.iter().map(|(name, _)| name.as_str())),
        names(&mut answers.iter().map(|answer| text(&answer["name"])))
    );
    for ((name, messages), expected) in refused.iter().zip(answers) {
        let body = json!({"messages": messages, "max_tokens": 128, "temperature": 0});
        let answer = post(address, CHAT, &body);
        assert_eq!(answer.status, expected["status"], "{name}");
        assert_eq!(answer.json(), expected["body"], "{name}");
    }
    assert_eq!(engine.job_count(), 0);
    println!("{} refusals", refused.len());
}
