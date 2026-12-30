//! `splash serve` on NemoChonk without a draft, from LLMBar's command line to
//! its SIGTERM.
//!
//! Run: `SPLASH_RUST_NEMO_GGUF=<path> cargo test -p splash --release --test
//! nemo_serve -- --ignored --nocapture`, with `decode/streams.json` and
//! `long/ids.u32` of `scripts/oracle/dump_nemo.py` in `testdata/oracle/nemo/`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "../common/client.rs"]
mod client;

use std::net::TcpStream;
use std::time::{Duration, Instant};

use client::{Served, Streamed, await_that, numbers, read_until};
use serde_json::{Value, json};

const CHAT: &str = "/v1/chat/completions";
const TEXT: &str = "/v1/completions";
/// The most tokens the oracle has after a text.
const COUNT: u32 = 257;
/// A prompt of many steps, whose reading takes a minute and more.
const LONG: usize = 32_768;
/// For the next answer after a client left: more than a step of the prompt
/// that still runs takes, and much less than the rest of the prompt.
const FREED: Duration = Duration::from_secs(10);
/// From LLMBar's asking the process to end to its killing it.
const LLMBAR_KILLS_AFTER: Duration = Duration::from_secs(20);

/// A file of the NemoChonk oracle.
fn oracle(name: &str) -> Vec<u8> {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/oracle/nemo/");
    std::fs::read(format!("{folder}{name}")).expect("the oracle's file")
}

/// The first tokens of the oracle's long text.
fn long_prompt() -> Vec<u32> {
    let bytes = oracle("long/ids.u32");
    let ids = &bytes.as_chunks().0[..LONG];
    ids.iter().map(|&id| u32::from_le_bytes(id)).collect()
}

/// In one test, for the server takes long to load.
#[test]
#[ignore = "needs NemoChonk's GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn a_server_does_what_llmbar_and_its_clients_need() {
    let model = std::env::var("SPLASH_RUST_NEMO_GGUF").expect("set SPLASH_RUST_NEMO_GGUF");
    let streams = serde_json::from_slice(&oracle("decode/streams.json")).expect("JSON");
    let long = long_prompt();

    let mut served = Served::start("nemochonk", 131_072, &model, None, None);
    becomes_ready(&served);
    // As far as they meet no near tie (`nemo_teacher`): the first to its end.
    for (name, tokens) in [
        ("text_count", COUNT),
        ("text_json", 230),
        ("text_recipe", 110),
    ] {
        completes_as_the_engine(&served, &streams, name, tokens);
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
    assert_eq!(models["data"][0]["id"], "nemochonk");
}

/// The first `tokens` of the oracle's stream `name`, or all of it with its count
/// and its end, asked for as the oracle did: with tokens, for before a text the
/// server writes a BOS.
fn completes_as_the_engine(served: &Served, streams: &Value, name: &str, tokens: u32) {
    let mut streams = streams["streams"].as_array().expect("streams").iter();
    let stream = streams.find(|stream| stream["name"] == name);
    let stream = stream.expect("the text");
    let body = json!({"prompt": stream["prompt_tokens"], "temperature": 0, "max_tokens": tokens});
    let answer = served.post(TEXT, &body).json();
    let choice = &answer["choices"][0];
    if tokens < COUNT {
        let [ours, theirs] = [choice, stream].map(|from| from["text"].as_str().expect("a text"));
        assert!(
            !ours.is_empty() && theirs.starts_with(ours),
            "{name}: {ours}"
        );
        return;
    }
    assert_eq!(choice["text"], stream["text"], "{name}");
    assert_eq!(choice["finish_reason"], stream["finish_reason"], "{name}");
    let count = |answer: &Value| answer["completion_tokens"].as_u64().expect("a count");
    assert_eq!(count(&answer["usage"]), count(stream), "{name}");
}

/// Whole answers, whose reasoning stands apart or is left out.
fn reasons_as_asked(served: &Served) {
    for (settings, reasons) in [
        (json!({"reasoning_effort": "low"}), true),
        (json!({"enable_thinking": false}), false),
    ] {
        let body = json!({
            "model": "nemochonk",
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
            "model": "nemochonk",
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
    // All but what opened the answer.
    assert!(cached + 2 >= input, "{cached} of the call's {input} tokens");
}

/// The model's own tags part its messages and are never in one.
fn shows_no_tag(texts: &[&str]) {
    for text in texts {
        for tag in ["THINK]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]", "</s>"] {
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
        leaves(served, begin_long(served, long, stream), FREED);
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
    assert_eq!(lines[0], "Loading · model nemochonk");
    let ready = "Ready · nemochonk · context 128K · text only · http://127.0.0.1:";
    assert!(lines[1].starts_with(ready), "{}", lines[1]);
    let stopping = "Stopping · releasing engine resources";
    assert!(lines.iter().any(|line| line == stopping));
    // Three texts, two chats, two calls with their results, and one after each
    // of the three clients that left.
    assert_eq!(done(lines).len(), 12);
    let chats = lines.iter().filter(|line| line.contains(" · effort "));
    let (on, off): (Vec<_>, Vec<_>) = chats
        .filter(|line| line.starts_with("Started · "))
        .partition(|line| line.ends_with(" · thinking on"));
    // One more thinks: the one whose client left it writing.
    assert_eq!((on.len(), off.len()), (4, 3));
}
