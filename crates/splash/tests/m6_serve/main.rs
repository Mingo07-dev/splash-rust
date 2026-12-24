//! `splash serve` on M6 with its draft, from LLMBar's command line to its
//! SIGTERM.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> SPLASH_RUST_DRAFT=<folder> cargo test
//! -p splash --release --test m6_serve -- --ignored --nocapture`, with
//! `testdata/oracle/decode/streams.json` of `scripts/oracle/dump_decode.py`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod client;

use std::process::Command;
use std::time::{Duration, Instant};

use client::{Answer, Served, await_that, read_answer, read_until};
use serde_json::{Value, json};

const CHAT: &str = "/v1/chat/completions";
const TEXT: &str = "/v1/completions";
/// Tokens after each of the oracle's texts.
const COUNT: u32 = 257;
/// Generations in the whole test: two texts, three that count, two of
/// mingo's, two with the tool, one whose client leaves, one after it, one that
/// SIGTERM ends.
const REQUESTS: u32 = 12;
/// The one that counts on from the one before; the next does too, but with
/// another salt.
const COUNTS_ON: usize = 4;
/// The one that the model answers with a tool's call; its result comes next.
const CALL: usize = 8;
/// The one whose client leaves.
const LEFT: u32 = 10;

/// The prompt of the oracle's text `name`.
fn oracle(name: &str) -> String {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/oracle/decode/streams.json"
    );
    let file = std::fs::read_to_string(path).expect("the oracle's streams");
    let value: Value = serde_json::from_str(&file).expect("JSON");
    let mut streams = value["streams"].as_array().expect("streams").iter();
    let stream = streams.find(|stream| stream["name"] == name);
    let prompt = stream.expect("the text")["prompt"].as_str();
    prompt.expect("its prompt").to_owned()
}

/// The text `splash generate` writes after `prompt`.
fn generated(model: &str, draft: &str, prompt: &str) -> String {
    let run = Command::new(env!("CARGO_BIN_EXE_splash"))
        .args(["generate", "--model", model, "--draft", draft])
        .args(["--prompt", prompt, "--temperature", "0"])
        .args(["--max-tokens", &COUNT.to_string()])
        .output()
        .expect("the binary runs");
    let error = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "{error}");
    let text = String::from_utf8(run.stdout).expect("text");
    text.strip_suffix('\n').expect("a last line").to_owned()
}

/// All in one test: two would load the model twice at once.
#[test]
#[ignore = "needs the M6 GGUF and its draft (SPLASH_RUST_M6_GGUF, SPLASH_RUST_DRAFT)"]
fn a_server_does_what_llmbar_and_its_clients_need() {
    let model = std::env::var("SPLASH_RUST_M6_GGUF").expect("set SPLASH_RUST_M6_GGUF");
    let draft = std::env::var("SPLASH_RUST_DRAFT").expect("set SPLASH_RUST_DRAFT");
    // Before the server, which would not fit in memory with it.
    let texts = ["text_quicksort", "text_html"].map(|name| {
        let prompt = oracle(name);
        let text = generated(&model, &draft, &prompt);
        (name, prompt, text)
    });

    let mut served = Served::start(&model, &draft);
    becomes_ready(&served);
    for (name, prompt, text) in &texts {
        completes_as_generate(&served, name, prompt, text);
    }
    counts_on(&served);
    answers_mingo(&served);
    calls_a_tool(&served);
    a_client_that_leaves_frees_the_engine(&served);
    ends_when_asked(&mut served);
    let lines = served.lines();
    println!("{}", lines.join("\n"));
    llmbar_reads(&lines);
}

/// It listens before the model is loaded, and says so.
fn becomes_ready(served: &Served) {
    let start = Instant::now();
    // Its first line comes once it listens, or says why it does not.
    await_that("its first line", || !served.lines().is_empty());
    for path in ["/ready", "/health"] {
        assert_eq!(served.get(path).status, 503, "{path} while it loads");
    }
    await_that("the model", || served.get("/ready").status == 200);
    println!("ready after {:.1} s", start.elapsed().as_secs_f64());
    assert_eq!(served.get("/health").status, 200);
    assert_eq!(served.get("/v1/models").status, 401);
}

fn completes_as_generate(served: &Served, name: &str, prompt: &str, text: &str) {
    let body = json!({"prompt": prompt, "temperature": 0, "max_tokens": COUNT});
    let answer = served.post(TEXT, &body).json();
    assert_eq!(answer["choices"][0]["text"], text, "{name}");
}

/// Three prompts, each beginning as the one before it, the last of them
/// another client's.
fn counts_on(served: &Served) {
    for (prompt, salt) in [
        ("One, two, three,", None),
        ("One, two, three, four,", None),
        ("One, two, three, four, five,", Some("another")),
    ] {
        let body = json!({"prompt": prompt, "max_tokens": 2, "cache_salt": salt});
        assert_eq!(served.post(TEXT, &body).status, 200);
    }
}

/// The request of `mingo llm run --provider llama`, while whose answer is
/// written it asks what is served.
fn answers_mingo(served: &Served) {
    for thinking in [true, false] {
        let body = json!({
            "model": "m6",
            "messages": [{"role": "user", "content": "What is 17 + 25? Explain it to a child."}],
            "chat_template_kwargs": {"enable_thinking": thinking},
        });
        let (started, done) = (served.count("Started ·"), served.count("Done ·"));
        let stream = served.begin(CHAT, &body);
        await_that("its start", || served.count("Started ·") > started);
        assert_eq!(served.get("/health").status, 200);
        let models = served.models();
        assert_eq!(models.status, 200);
        assert_eq!(models.json()["data"][0]["id"], "m6");
        assert_eq!(served.count("Done ·"), done, "nothing ran meanwhile");
        let Answer { status, body } = read_answer(stream);
        assert_eq!(status, 200, "{body}");
        let answer: Value = serde_json::from_str(&body).expect("JSON");
        let message = &answer["choices"][0]["message"];
        let content = message["content"].as_str().expect("an answer");
        assert!(content.contains("42"), "{content}");
        let reasoning = message["reasoning_content"].as_str().unwrap_or_default();
        assert_eq!(!reasoning.is_empty(), thinking, "{reasoning}");
    }
}

/// A streamed chat in which the model asks for a tool, gets its result and
/// answers with it.
fn calls_a_tool(served: &Served) {
    let question = json!({"role": "user", "content": "What is the weather like in Rome now?"});
    let chat = |messages: Value| {
        let body = json!({
            "model": "m6",
            "messages": messages,
            "stream": true,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": false},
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
        Streamed::from(served.post(CHAT, &body).events())
    };

    let call = chat(json!([question]));
    assert_eq!(call.reason, "tool_calls");
    assert_eq!(call.tool, "current_weather");
    let arguments: Value = serde_json::from_str(&call.arguments).expect("whole arguments");
    assert_eq!(arguments, json!({"city": "Rome"}));

    let asked = json!({"role": "assistant", "content": call.content, "tool_calls": [{
        "id": call.id,
        "type": "function",
        "function": {"name": call.tool, "arguments": call.arguments},
    }]});
    let result = json!({"role": "tool", "tool_call_id": call.id, "content": "31 °C, thunderstorm"});
    let answer = chat(json!([question, asked, result]));
    assert_eq!(answer.reason, "stop");
    assert!(answer.content.contains("31"), "{}", answer.content);
}

/// A streamed answer put together, with its only call if it has one.
#[derive(Default)]
struct Streamed {
    content: String,
    id: String,
    tool: String,
    arguments: String,
    reason: String,
}

impl From<Vec<Value>> for Streamed {
    fn from(events: Vec<Value>) -> Self {
        let mut whole = Self::default();
        let add = |to: &mut String, part: &Value| to.push_str(part.as_str().unwrap_or_default());
        for event in events {
            let choice = &event["choices"][0];
            add(&mut whole.content, &choice["delta"]["content"]);
            add(&mut whole.reason, &choice["finish_reason"]);
            let call = &choice["delta"]["tool_calls"][0];
            add(&mut whole.id, &call["id"]);
            add(&mut whole.tool, &call["function"]["name"]);
            add(&mut whole.arguments, &call["function"]["arguments"]);
        }
        whole
    }
}

/// Asks for more than anybody would wait for, and reads its first words.
fn begin_a_novel(served: &Served) -> std::net::TcpStream {
    let body = json!({
        "messages": [{"role": "user", "content": "Write a novel of twenty chapters."}],
        "stream": true,
        "chat_template_kwargs": {"enable_thinking": true},
    });
    let mut stream = served.begin(CHAT, &body);
    read_until(&mut stream, "\"reasoning_content\":\"");
    stream
}

fn a_client_that_leaves_frees_the_engine(served: &Served) {
    let cancelled = served.count("Cancelled ·");
    drop(begin_a_novel(served));
    await_that("its end", || served.count("Cancelled ·") > cancelled);
    let start = Instant::now();
    let body = json!({"prompt": "One, two,", "temperature": 0, "max_tokens": 16});
    served.post(TEXT, &body);
    assert!(start.elapsed() < Duration::from_secs(5), "it went on");
}

/// Even with a generation under way.
fn ends_when_asked(served: &mut Served) {
    let _reader = begin_a_novel(served);
    let start = Instant::now();
    let status = served.terminate();
    println!("ended after {:.2} s", start.elapsed().as_secs_f64());
    assert!(status.success(), "{status}");
    assert!(start.elapsed() < Duration::from_secs(5), "too slow an end");
}

/// The lines LLMBar looks for, each with the numbers it takes from it.
fn llmbar_reads(lines: &[String]) {
    assert_eq!(lines[0], "Loading · model m6");
    let ready = "Ready · m6 · context 256K · text only · http://127.0.0.1:";
    assert!(lines[1].starts_with(ready), "{}", lines[1]);
    let stopping = "Stopping · releasing engine resources";
    assert!(lines.iter().any(|line| line == stopping));

    let find = |start: String| lines.iter().find(|line| line.starts_with(&start));
    let mut done = Vec::new();
    // The last was under way at the end of the process, which may be faster
    // than its last line.
    for request in 1..REQUESTS {
        for start in ["Started · request ", "TTFT of request "] {
            assert!(find(format!("{start}{request}")).is_some(), "{start}");
        }
        if request == LEFT {
            let cancelled = find(format!("Cancelled · request {request} · "));
            assert!(cancelled.is_some(), "no end of request {request}");
            continue;
        }
        let end = find(format!("Done · request {request} · "));
        done.push(numbers(end.expect("its end")));
    }
    assert!(find(format!("Started · request {REQUESTS} · ")).is_some());
    let first = find("TTFT of request 1: ".to_owned()).expect("the first token");
    let time = first.split(' ').nth(4).expect("its time");
    let time: f64 = time.parse().expect("a number");
    assert!(time < 1000.0, "the first client waits: {first}");
    let ([input, ..], [_, cached, _]) = (done[CALL - 1], done[CALL]);
    assert_eq!(cached, input, "the call's prompt was read again");
    let [own, another] = [COUNTS_ON, COUNTS_ON + 1].map(|request| done[request - 1][1]);
    assert!(own > 0, "the client's own prompt was read again");
    assert_eq!(another, 0, "gone on from another client's prompt");
}

/// The input, cached and output tokens of a request's last line.
fn numbers(done: &str) -> [u32; 3] {
    let parts: Vec<&str> = done.split(" · ").collect();
    let tokens = [(2, "input "), (3, "cached "), (4, "output ")].map(|(at, name)| {
        let number = parts[at].strip_prefix(name).expect(name);
        number.replace(',', "").parse().expect(name)
    });
    let time = parts[5].strip_prefix("TTFT ").expect("a time");
    let time = time.strip_suffix('s').expect("seconds");
    time.parse::<f64>().expect("a number");
    let speed = parts[6].strip_suffix(" tok/s").expect("a speed");
    speed.parse::<f64>().expect("a number");
    tokens
}
