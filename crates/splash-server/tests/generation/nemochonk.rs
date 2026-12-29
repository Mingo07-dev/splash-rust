//! Requests to a model that chats as NemoChonk does.

use serde_json::json;

use super::common::Step;
use super::glimmer::{question, streamed};
use super::*;

const SAID: &str = "hm[/THINK]Let me see.[TOOL_CALLS]find[ARGS]{\"text\": \"a\", \"count\": 3}";
const ARGUMENTS: &str = r#"{"text": "a", "count": 3}"#;

fn saying(text: &str) -> Served {
    let tokens = tiny::nemochonk_tokenizer().encode(text, true);
    let tokens = tokens
        .into_iter()
        .map(|id| Step::Send(Event::Tokens(vec![id])));
    let script = [started()]
        .into_iter()
        .chain(tokens)
        .chain([finished(FinishReason::Stop)]);
    let chat = Chat::new(
        ChatFormat::NemoChonk,
        tiny::nemochonk_tokenizer(),
        tiny::nemochonk_template(),
    );
    serve_chat(chat, config(), script.collect())
}

#[test]
fn an_answer_has_its_reasoning_and_its_calls_apart() {
    let served = saying(SAID);
    let body = question(json!({"tools": tools()}));
    let answer = served.post(CHAT, &body).json();
    let choice = &answer["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["reasoning_content"], "hm");
    assert_eq!(choice["message"]["content"], "Let me see.");
    let function = &choice["message"]["tool_calls"][0]["function"];
    assert_eq!(*function, json!({"name": "find", "arguments": ARGUMENTS}));
    let reasoning = json!({"reasoning_tokens": 2});
    assert_eq!(answer["usage"]["completion_tokens_details"], reasoning);

    let whole = streamed(&served, body);
    assert_eq!(whole["reasoning_content"], "hm");
    assert_eq!(whole["content"], "Let me see.");
    assert_eq!(whole["name"], "find");
    assert_eq!(whole["arguments"], ARGUMENTS);
    assert_eq!(whole["usage"]["completion_tokens_details"], reasoning);
}

#[test]
fn without_reasoning_the_prompt_closes_it() {
    let served = saying("Hello");
    let body = question(json!({"reasoning_effort": "none"}));
    let answer = served.post(CHAT, &body).json();
    let message = &answer["choices"][0]["message"];
    assert_eq!(message["content"], "Hello");
    assert!(message.get("reasoning_content").is_none(), "{message}");
    let closed = tiny::nemochonk_tokenizer().encode("[THINK][/THINK]", true);
    assert!(served.engine.job().prompt.ends_with(&closed));
}
