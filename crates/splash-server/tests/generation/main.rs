//! The routes that generate, over real sockets, with an engine that plays a
//! script.
//!
//! Cases in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! dev/tests/server/test_request_contract.py, test_server_streaming.py,
//! test_server_lifecycle.py and test_native_backend.py (Apache-2.0; see NOTICE).

#[path = "../common/mod.rs"]
mod common;
#[path = "../common/tiny.rs"]
mod tiny;

mod complete;
mod endings;
mod glimmer;
mod nemochonk;
mod pictures;
mod streamed;

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use common::{FakeEngine, Lines, Step, config, start};
use serde_json::{Value, json};
use splash_server::{Chat, ChatFormat, Config, Event, FinishReason, Log};

const CHAT: &str = "/v1/chat/completions";
const TEXT: &str = "/v1/completions";

struct Served {
    address: SocketAddr,
    engine: Arc<FakeEngine>,
    log: Lines,
}

/// A server whose engine plays `script` for every job.
fn serve(script: Vec<Step>) -> Served {
    serve_as(config(), script)
}

fn serve_as(config: Config, script: Vec<Step>) -> Served {
    serve_chat(
        Chat::new(ChatFormat::Qwen4, tiny::tokenizer(), tiny::template()),
        config,
        script,
    )
}

/// As `serve`, of a model that chats as Muse Glimmer does.
fn serve_glimmer(script: Vec<Step>) -> Served {
    let chat = Chat::new(
        ChatFormat::Glimmer,
        tiny::glimmer_tokenizer(),
        tiny::glimmer_template(),
    );
    serve_chat(chat, config(), script)
}

fn serve_chat(chat: Chat, config: Config, script: Vec<Step>) -> Served {
    let engine = Arc::new(FakeEngine::default());
    engine.play(script);
    let log = Lines::default();
    let address = start(config, chat, engine.clone(), Log::new(log.clone()));
    Served {
        address,
        engine,
        log,
    }
}

impl Served {
    fn post(&self, path: &str, body: &Value) -> common::Answer {
        common::post(self.address, path, body)
    }
}

fn started() -> Step {
    Step::Send(Event::Started { cached_tokens: 0 })
}

/// `text` as tokens that come together, its tags as tokens of their own.
fn said(text: &str) -> Step {
    Step::Send(Event::Tokens(tiny::tokenizer().encode(text, true)))
}

fn finished(reason: FinishReason) -> Step {
    Step::Send(Event::Finished(reason))
}

fn wait(milliseconds: u64) -> Step {
    Step::Wait(Duration::from_millis(milliseconds))
}

/// A model that says `pieces` and ends its answer.
fn saying(pieces: &[&str]) -> Vec<Step> {
    let pieces = pieces.iter().map(|piece| said(piece));
    [started()]
        .into_iter()
        .chain(pieces)
        .chain([finished(FinishReason::Stop)])
        .collect()
}

/// A chat request with `fields` besides, whose reasoning is off.
fn chat(fields: Value) -> Value {
    let mut body = json!({"model": "m6", "messages": [{"role": "user", "content": "Hi"}],
                          "chat_template_kwargs": {"enable_thinking": false}});
    merge(&mut body, fields);
    body
}

/// A text completion of three tokens with `fields` besides.
fn text(fields: Value) -> Value {
    let mut body = json!({"model": "m6", "prompt": [97, 98, 99], "max_tokens": 100});
    merge(&mut body, fields);
    body
}

fn merge(body: &mut Value, fields: Value) {
    let Value::Object(fields) = fields else {
        panic!("fields must be an object");
    };
    body.as_object_mut().expect("an object").extend(fields);
}

/// The `tools` of a request that offers `find`.
fn tools() -> Value {
    json!([{"type": "function", "function": {
        "name": "find",
        "description": "finds",
        "parameters": {"type": "object", "properties": {
            "text": {"type": "string"}, "count": {"type": "integer"},
        }},
    }}])
}

/// A call of `find` as the model writes it.
fn call(parameter: &str, value: &str) -> String {
    format!(
        "<tool_call>\n<function=find>\n<parameter={parameter}>\n{value}\n</parameter>\n\
         </function>\n</tool_call>"
    )
}
