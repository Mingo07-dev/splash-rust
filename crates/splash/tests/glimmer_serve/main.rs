//! `splash serve` on Muse Glimmer with its draft, from LLMBar's command line
//! to its SIGTERM.
//!
//! Run: `SPLASH_RUST_GLIMMER_GGUF=<path> SPLASH_RUST_GLIMMER_DRAFT=<folder>
//! SPLASH_RUST_GLIMMER_MMPROJ=<path> cargo test -p splash --release --test
//! glimmer_serve -- --ignored --nocapture`, with `decode/streams.json`,
//! `long/ids.u32` and `vision/` of the Glimmer oracle in
//! `testdata/oracle/glimmer/`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "../common/client.rs"]
mod client;
mod pictures;
#[path = "../../../splash-server/tests/common/vision.rs"]
mod vision;

use std::net::TcpStream;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use client::{Served, Streamed, await_that, numbers, read_until};
use serde_json::{Value, json};

const CHAT: &str = "/v1/chat/completions";
const TEXT: &str = "/v1/completions";
/// The most tokens the oracle has after a text.
const COUNT: u32 = 257;
/// A prompt of eight steps, whose reading takes minutes.
const LONG: usize = 16_384;
/// More than the two steps of a prompt that may be under way, 20 s each, and
/// much less than the whole of it.
const TWO_STEPS: Duration = Duration::from_secs(60);
/// From LLMBar's asking the process to end to its killing it.
const LLMBAR_KILLS_AFTER: Duration = Duration::from_secs(20);

/// A file of the Glimmer oracle.
fn oracle(name: &str) -> Vec<u8> {
    let folder = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/oracle/glimmer/"
    );
    std::fs::read(format!("{folder}{name}")).expect("the oracle's file")
}

/// The first tokens of the oracle's long text.
fn long_prompt() -> Vec<u32> {
    let bytes = oracle("long/ids.u32");
    let ids = &bytes.as_chunks().0[..LONG];
    ids.iter().map(|&id| u32::from_le_bytes(id)).collect()
}

/// The memory for a model: two do not fit in it.
fn room() -> MutexGuard<'static, ()> {
    static ROOM: Mutex<()> = Mutex::new(());
    ROOM.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The path that the variable `name` holds.
fn path(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("set {name}"))
}

#[test]
#[ignore = "needs Glimmer's GGUF, draft and projector (SPLASH_RUST_GLIMMER_GGUF, SPLASH_RUST_GLIMMER_DRAFT, SPLASH_RUST_GLIMMER_MMPROJ)"]
fn a_server_with_a_projector_answers_about_pictures() {
    let _room = room();
    let model = path("SPLASH_RUST_GLIMMER_GGUF");
    let draft = path("SPLASH_RUST_GLIMMER_DRAFT");
    pictures::answers_as_splash_m1(&model, &draft, &path("SPLASH_RUST_GLIMMER_MMPROJ"));
}

/// All that needs no picture, in one test: each server takes long to load.
#[test]
#[ignore = "needs Glimmer's GGUF and draft (SPLASH_RUST_GLIMMER_GGUF, SPLASH_RUST_GLIMMER_DRAFT)"]
fn a_server_does_what_llmbar_and_its_clients_need() {
    let _room = room();
    let model = path("SPLASH_RUST_GLIMMER_GGUF");
    let draft = path("SPLASH_RUST_GLIMMER_DRAFT");
    let streams = serde_json::from_slice(&oracle("decode/streams.json")).expect("JSON");
    let long = long_prompt();

    let mut served = Served::start("glimmer", 131_072, &model, &draft, None);
    becomes_ready(&served);
    // Ours are the same to the end: none meets a near tie before it.
    for name in ["text_html", "chat_sql_joins", "chat_multiturn"] {
        completes_as_splash_m1(&served, &streams, name);
    }
    reasons_as_asked(&served);
    for reasoning in [
        json!({"reasoning_effort": "low"}),
        json!({"enable_thinking": false}),
    ] {
        calls_a_tool(&served, &reasoning);
    }
    a_client_that_leaves_frees_the_engine(&served, &long);
    ends_when_asked(&mut served, &long);
    let lines = served.lines();
    println!("{}", lines.join("\n"));
    llmbar_reads(&lines);
}

/// It listens before the model is loaded, and says so.
fn becomes_ready(served: &Served) {
    let start = Instant::now();
    // Its first line comes once it listens, or says why it does not.
    await_that("its first line", || !served.lines().is_empty());
    assert_eq!(served.get("/ready").status, 503);
    await_that("the model", || served.get("/ready").status == 200);
    println!("ready after {:.1} s", start.elapsed().as_secs_f64());
    assert_eq!(served.get("/v1/models").status, 401);
    let models = served.models().json();
    assert_eq!(models["data"][0]["id"], "glimmer");
}

/// The text, the count and the end of the oracle's stream `name`, asked for as
/// the oracle did: with tokens, for before a text the server writes a BOS.
fn completes_as_splash_m1(served: &Served, streams: &Value, name: &str) {
    let mut streams = streams["streams"].as_array().expect("streams").iter();
    let stream = streams.find(|stream| stream["name"] == name);
    let stream = stream.expect("the text");
    let body = json!({"prompt": stream["prompt_tokens"], "temperature": 0, "max_tokens": COUNT});
    let answer = served.post(TEXT, &body).json();
    let choice = &answer["choices"][0];
    assert_eq!(choice["text"], stream["text"], "{name}");
    assert_eq!(choice["finish_reason"], stream["finish_reason"], "{name}");
    let count = |answer: &Value| answer["completion_tokens"].as_u64().expect("a count");
    // splash-m1 counts the token that ends an answer too.
    let ended = u64::from(choice["finish_reason"] == "stop");
    assert_eq!(count(&answer["usage"]) + ended, count(stream), "{name}");
}

/// Whole answers, whose reasoning stands apart or is left out.
fn reasons_as_asked(served: &Served) {
    for (settings, reasons) in [
        (json!({"reasoning_effort": "low"}), true),
        (json!({"enable_thinking": false}), false),
    ] {
        let body = json!({
            "model": "glimmer",
            "messages": [{"role": "user", "content": "What is 17 + 25? Explain it to a child."}],
            "chat_template_kwargs": settings,
        });
        let answer = served.post(CHAT, &body).json();
        let message = &answer["choices"][0]["message"];
        let content = message["content"].as_str().expect("an answer");
        assert!(content.contains("42"), "{content}");
        let reasoning = message["reasoning_content"].as_str().unwrap_or_default();
        assert_eq!(!reasoning.is_empty(), reasons, "{reasoning}");
        shows_no_tag(&[content, reasoning]);
    }
}

/// A streamed chat in which the model asks for a tool, gets its result and
/// answers with it.
fn calls_a_tool(served: &Served, settings: &Value) {
    let question = json!({"role": "user", "content": "What is the weather like in Rome now?"});
    let chat = |messages: Value| {
        let body = json!({
            "model": "glimmer",
            "messages": messages,
            "stream": true,
            "temperature": 0,
            "chat_template_kwargs": settings,
            "tools": [{"type": "function", "function": {
                "name": "current_weather",
                "description": "The weather in a city at this moment",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }}],
        });
        let answer = Streamed::from(served.post(CHAT, &body).events());
        shows_no_tag(&[&answer.content, &answer.reasoning]);
        let withheld = settings["enable_thinking"] == false;
        assert!(
            !withheld || answer.reasoning.is_empty(),
            "{}",
            answer.reasoning
        );
        answer
    };

    let call = chat(json!([question]));
    assert_eq!(call.reason, "tool_calls");
    assert_eq!(call.tool, "current_weather");
    let arguments: Value = serde_json::from_str(&call.arguments).expect("whole arguments");
    assert_eq!(arguments, json!({"city": "Rome"}));

    let asked = json!({
        "role": "assistant",
        "content": call.content,
        "reasoning_content": call.reasoning,
        "tool_calls": [{
            "id": call.id,
            "type": "function",
            "function": {"name": call.tool, "arguments": call.arguments},
        }],
    });
    let result = json!({"role": "tool", "tool_call_id": call.id, "content": "31 °C, thunderstorm"});
    let answer = chat(json!([question, asked, result]));
    assert_eq!(answer.reason, "stop");
    assert!(answer.content.contains("31"), "{}", answer.content);
    let [.., [input, ..], [_, cached, _]] = done(&served.lines())[..] else {
        panic!("less than two answers");
    };
    assert_eq!(cached, input, "the call's prompt was read again");
}

/// The model's own tags part its messages and are never in one.
fn shows_no_tag(texts: &[&str]) {
    for text in texts {
        for tag in ["<|", "<atem:", "to=user", "to=self"] {
            assert!(!text.contains(tag), "{tag} in {text}");
        }
    }
}

/// While it writes, and while it reads a prompt that takes minutes.
fn a_client_that_leaves_frees_the_engine(served: &Served, long: &[u32]) {
    let novel = json!({
        "messages": [{"role": "user", "content": "Write a novel of twenty chapters."}],
        "stream": true,
    });
    let mut stream = served.begin(CHAT, &novel);
    read_until(&mut stream, "\"reasoning_content\":\"");
    leaves(served, stream, Duration::from_secs(5));
    for stream in [true, false] {
        leaves(served, begin_long(served, long, stream), TWO_STEPS);
    }
}

/// The next client is answered within `patience` of the end of `stream`.
fn leaves(served: &Served, stream: TcpStream, patience: Duration) {
    let cancelled = served.count("Cancelled ·");
    drop(stream);
    let start = Instant::now();
    let body = json!({"prompt": "One, two,", "temperature": 0, "max_tokens": 16});
    served.post(TEXT, &body);
    let time = start.elapsed();
    println!("the next answered after {:.1} s", time.as_secs_f64());
    assert_eq!(served.count("Cancelled ·"), cancelled + 1);
    assert!(time < patience, "it went on");
}

/// Asks for what follows a long prompt, which the engine then begins to read.
fn begin_long(served: &Served, long: &[u32], stream: bool) -> TcpStream {
    let started = served.count("Started ·");
    let body = json!({"prompt": long, "max_tokens": 16, "stream": stream});
    let stream = served.begin(TEXT, &body);
    await_that("its start", || served.count("Started ·") > started);
    stream
}

/// Before LLMBar kills it, even with a step of a long prompt under way.
fn ends_when_asked(served: &mut Served, long: &[u32]) {
    let _reader = begin_long(served, long, true);
    let start = Instant::now();
    let status = served.terminate();
    println!("ended after {:.2} s", start.elapsed().as_secs_f64());
    assert!(status.success(), "{status}");
    assert!(start.elapsed() < LLMBAR_KILLS_AFTER, "too slow an end");
}

/// The numbers of each answer that came to its end.
fn done(lines: &[String]) -> Vec<[u32; 3]> {
    let done = lines.iter().filter(|line| line.starts_with("Done · "));
    done.map(|line| numbers(line)).collect()
}

/// The lines LLMBar looks for, each with the numbers it takes from it.
fn llmbar_reads(lines: &[String]) {
    assert_eq!(lines[0], "Loading · model glimmer");
    let ready = "Ready · glimmer · context 128K · text only · http://127.0.0.1:";
    assert!(lines[1].starts_with(ready), "{}", lines[1]);
    let stopping = "Stopping · releasing engine resources";
    assert!(lines.iter().any(|line| line == stopping));
    // Three texts, two chats, two calls with their results, and one after each
    // of the three clients that left.
    assert_eq!(done(lines).len(), 12);
    let started = lines.iter().filter(|line| line.starts_with("Started · "));
    for line in started {
        assert!(
            !line.contains("thinking"),
            "the model opens it itself: {line}"
        );
    }
}
