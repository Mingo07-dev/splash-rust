//! Compares what the server makes of requests with pictures with splash-m1's:
//! the prompts and the refusals of the vision oracle.
//!
//! Run with:
//! SPLASH_RUST_GLIMMER_GGUF=<path> cargo test -p splash-server --test glimmer_pictures -- --ignored

mod common;
#[path = "common/glimmer.rs"]
mod glimmer;
#[path = "common/vision.rs"]
mod vision;

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;

use common::{FakeEngine, config, post, start};
use serde_json::{Value, json};
use splash_image::Budget;
use splash_server::{Chat, ChatFormat, Log};
use vision::{data_url, list, picture_part, picture_url, request, text};

const CHAT: &str = "/v1/chat/completions";

/// A server with splash-m1's context, that sees.
fn serve() -> (SocketAddr, Arc<FakeEngine>) {
    let engine = Arc::new(FakeEngine::with_context(131_072));
    let (tokenizer, template) = glimmer::model();
    let chat = Chat::new(ChatFormat::Glimmer, tokenizer, template);
    let chat = chat.with_pictures(Budget::default()).expect("its tokens");
    let log = Log::new(std::io::sink());
    (start(config(), chat, engine.clone(), log), engine)
}

#[test]
#[ignore = "needs Muse Glimmer's GGUF file and the vision oracle"]
fn the_prompts_are_those_of_splash_m1() {
    let (address, engine) = serve();
    let cases = vision::json("cases.json");
    let digests: HashMap<&str, &str> = list(&cases["pictures"])
        .iter()
        .map(|picture| (text(&picture["name"]), text(&picture["digest"])))
        .collect();
    let prompts = vision::json("prompts.json");
    for case in list(&prompts) {
        let name = text(&case["name"]);
        // The engine has no answer: its job is all that is wanted.
        post(address, CHAT, &request(case));
        let job = engine.job();
        assert_eq!(json!(job.prompt), case["ids"], "{name}");
        let digest = |bytes: [u8; 16]| bytes.map(|byte| format!("{byte:02x}")).concat();
        let found = job.pictures.iter().map(|picture| {
            let image = &picture.image;
            (picture.offset, image.grid.tokens(), digest(image.digest))
        });
        let expected = list(&case["spans"]).iter().map(|span| {
            let number = |field: &str| span[field].as_u64().expect(field);
            let digest = digests[text(&span["picture"])].to_owned();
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
fn refused() -> Vec<(String, Value)> {
    let ask = json!({"type": "text", "text": "What is this?"});
    let user = |parts: &[Value]| json!({"role": "user", "content": parts});
    let tiny = picture_part(&json!(picture_url("tiny")));
    let over = picture_part(&json!(picture_url("over")));
    let beside = |part: Value| json!([user(&[part, ask.clone()])]);

    let cases = vision::json("cases.json");
    let bad = list(&cases["refused"]).iter();
    let bad = bad.filter(|case| case.get("error").is_some()).map(|case| {
        let part = picture_part(&json!(refused_url(case)));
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
            ("fill_the_context", json!([user(&vec![over; 32])])),
        ]
        .map(|(name, messages)| (name.to_owned(), messages)),
    );
    refused
}

/// The URL of a case that splash-m1 refused: a file, or a text made for it.
fn refused_url(case: &Value) -> String {
    if let Some(file) = case["file"].as_str() {
        return data_url(file);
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

#[test]
#[ignore = "needs Muse Glimmer's GGUF file and the vision oracle"]
fn the_refusals_are_those_of_splash_m1() {
    let (address, engine) = serve();
    let answers = vision::json("errors.json");
    let refused = refused();
    let names =
        |names: &mut dyn Iterator<Item = &str>| names.map(str::to_owned).collect::<Vec<_>>();
    assert_eq!(
        names(&mut refused.iter().map(|(name, _)| name.as_str())),
        names(&mut list(&answers).iter().map(|answer| text(&answer["name"])))
    );
    for ((name, messages), expected) in refused.iter().zip(list(&answers)) {
        let body = json!({"messages": messages, "max_tokens": 128, "temperature": 0});
        let answer = post(address, CHAT, &body);
        assert_eq!(answer.status, expected["status"], "{name}");
        assert_eq!(answer.json(), expected["body"], "{name}");
    }
    assert_eq!(engine.job_count(), 0);
    println!("{} refusals", refused.len());
}
