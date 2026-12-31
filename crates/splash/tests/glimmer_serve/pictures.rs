//! Prompts with pictures, on a server that LLMBar starts with a projector:
//! splash-m1's answers to the vision oracle, and what a picture costs those who
//! wait while it is encoded.

use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use splash_gguf::GgufFile;
use splash_tokenizer::Tokenizer;

use super::client::{Served, Streamed, await_that};
use super::vision::{Oracle, list, picture_part, text};
use super::{
    CHAT, FREED, LLMBAR_KILLS_AFTER, becomes_ready, completes_as_splash_m1, done, leaves, oracle,
    reasons_as_asked, shows_no_tag,
};

/// Answers that leave splash-m1's: after how many tokens, and how far the two
/// best lie apart there, as `glimmer_pictures` of `splash-engine` says.
const NEAR_TIES: [(&str, usize, f32); 5] = [
    ("photo420", 7, 0.113),
    ("photo444", 0, 0.072),
    ("mirrored", 3, 0.093),
    ("webp", 36, 0.063),
    // In the message that the model writes to itself before the text.
    ("tool_picture", 29, 0.006),
];
/// Until the GPU has a picture well under way.
const BEGUN: Duration = Duration::from_secs(3);

/// The pictures, prompts and answers of splash-m1.
fn pictures() -> Oracle {
    Oracle::new("glimmer", json!({"current_date": "2026-12-27"}))
}

pub fn answers_as_splash_m1(model: &str, draft: &str, projector: &str) {
    let file = GgufFile::open(model).expect("the model opens");
    let tokenizer = Tokenizer::from_metadata(&file.header().metadata).expect("its tokenizer");

    let mut served = Served::start("glimmer", 131_072, model, Some(draft), Some(projector));
    becomes_ready(&served);
    let (prompts, answers) = (
        pictures().json("prompts.json"),
        pictures().json("answers.json"),
    );
    for (case, expected) in list(&prompts).iter().zip(list(&answers)) {
        assert_eq!(case["name"], expected["name"]);
        answers_case(&served, &tokenizer, case, expected);
    }
    answers_the_same_again(&served, &prompts, "exact");
    let streams = serde_json::from_slice(&oracle("decode/streams.json")).expect("JSON");
    completes_as_splash_m1(&served, &streams, "chat_sql_joins");
    reasons_as_asked(&served);

    let two = begin_pictures(&served, 2);
    leaves(&served, two, FREED);
    ends_within_a_picture(&mut served);
    let lines = served.lines();
    println!("{}", lines.join("\n"));
    llmbar_reads(&lines);
}

/// The answer to a case of the oracle, whole.
fn answers_case(served: &Served, tokenizer: &Tokenizer, case: &Value, expected: &Value) {
    let name = text(&case["name"]);
    let start = Instant::now();
    let answer = served.post(CHAT, &pictures().request(case)).json();
    let time = start.elapsed().as_secs_f64();
    let message = &answer["choices"][0]["message"];
    let (ours, theirs) = (text(&message["content"]), &expected["message"]["content"]);
    shows_no_tag(&[ours]);
    let reasoning = message["reasoning_content"].as_str();
    assert_eq!(reasoning.unwrap_or_default(), "", "{name}");
    let count = answer["usage"]["completion_tokens"].as_u64().unwrap();
    let ids = list(&case["ids"]).len();
    assert_eq!(answer["usage"]["prompt_tokens"], ids, "{name}");
    let [.., [input, cached, _]] = done(&served.lines())[..] else {
        panic!("no answer");
    };
    assert_eq!(input as usize, ids, "{name}");
    if name == "second_turn_2" {
        // Of the turn before, only its answer is read, and what came next.
        let before = list(&pictures().json("prompts.json"))
            .iter()
            .find(|case| case["name"] == "second_turn")
            .map(|case| list(&case["ids"]).len());
        assert_eq!(Some(cached as usize), before);
    }

    let Some((_, same, margin)) = NEAR_TIES.iter().find(|(tie, ..)| *tie == name) else {
        println!("{name}: {count} tokens, all the same, {time:.1} s, {cached} cached");
        assert_eq!(ours, theirs, "{name}");
        assert_eq!(expected["completion_tokens"], count, "{name}");
        assert_eq!(answer["choices"][0]["finish_reason"], "stop", "{name}");
        return;
    };
    println!("{name}: {count} tokens, a near tie ({margin}) after {same}, {time:.1} s: {ours}");
    let tokens: Vec<u32> = serde_json::from_value(expected["tokens"].clone()).expect("tokens");
    if expected["completion_tokens"] == tokens.len() + 1 {
        let shared = tokenizer.decode(&tokens[..*same], true);
        assert!(ours.starts_with(&shared), "{name}: {ours}");
    } else {
        // More was written than is shown.
        assert!(count as usize > tokenizer.encode(ours, false).len());
    }
}

/// The same request again, whole and streamed.
fn answers_the_same_again(served: &Served, prompts: &Value, name: &str) {
    let case = list(prompts).iter().find(|case| case["name"] == name);
    let mut body = pictures().request(case.expect(name));
    let whole = served.post(CHAT, &body).json();
    body["stream"] = json!(true);
    let streamed = Streamed::from(served.post(CHAT, &body).events());
    let answers = pictures().json("answers.json");
    let answer = list(&answers).iter().find(|answer| answer["name"] == name);
    let expected = &answer.expect(name)["message"]["content"];
    assert_eq!(&whole["choices"][0]["message"]["content"], expected);
    assert_eq!(&streamed.content, expected);
}

/// Asks about `count` pictures of the largest size, the first of which the
/// engine then begins to encode.
fn begin_pictures(served: &Served, count: usize) -> std::net::TcpStream {
    let started = served.count("Started ·");
    let mut parts = vec![picture_part(&json!(pictures().picture_url("over"))); count];
    parts.push(json!({"type": "text", "text": "What is this?"}));
    let body = json!({"messages": [{"role": "user", "content": parts}]});
    let stream = served.begin(CHAT, &body);
    await_that("its start", || served.count("Started ·") > started);
    thread::sleep(BEGUN);
    stream
}

/// Before LLMBar kills it.
fn ends_within_a_picture(served: &mut Served) {
    let _reader = begin_pictures(served, 1);
    let start = Instant::now();
    let status = served.terminate();
    println!("ended after {:.2} s", start.elapsed().as_secs_f64());
    assert!(status.success(), "{status}");
    assert!(start.elapsed() < LLMBAR_KILLS_AFTER, "too slow an end");
}

/// The lines LLMBar looks for, and nothing of a picture.
fn llmbar_reads(lines: &[String]) {
    assert_eq!(lines[0], "Loading · model glimmer");
    let ready = "Ready · glimmer · context 128K · http://127.0.0.1:";
    assert!(lines[1].starts_with(ready), "{}", lines[1]);
    for line in lines {
        assert!(!line.contains("base64") && line.len() < 200, "{line}");
    }
}
