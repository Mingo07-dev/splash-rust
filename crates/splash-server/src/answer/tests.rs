//! Bodies as paperniuk/splash 1.8.2-m1 (9fbac1ee) answers them,
//! dev/tests/server/test_chat_completions.py, test_text_completions.py and
//! test_tool_calls.py (Apache-2.0; see NOTICE).

use std::time::Instant;

use super::*;

fn answer(kind: Kind) -> Answer {
    Answer {
        kind,
        id: "7f".to_owned(),
        created: 9,
        model: "m6".to_owned(),
    }
}

fn tally() -> Tally {
    Tally::new(4, Instant::now())
}

fn call_deltas() -> [Delta; 3] {
    let more = |arguments: &str| Delta::ToolArguments {
        index: 0,
        arguments: arguments.to_owned(),
    };
    let start = Delta::ToolStart {
        index: 0,
        name: "f".to_owned(),
    };
    [start, more("{\"a\":"), more("1}")]
}

#[test]
fn a_chat_answer_holds_only_what_the_model_wrote() {
    let mut message = Message::default();
    message.extend(["Hel", "lo"].map(|text| Delta::Content(text.to_owned())));
    let tally = tally();
    assert_eq!(
        answer(Kind::Chat).whole(message, "stop", &tally),
        json!({"id": "chatcmpl-7f", "object": "chat.completion", "created": 9, "model": "m6",
               "choices": [{"index": 0, "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Hello"}}],
               "usage": tally.usage(), "timings": tally.timings()})
    );
}

#[test]
fn reasoning_and_calls_have_fields_of_their_own() {
    let mut message = Message::default();
    message.extend([Delta::Reasoning("hm".to_owned())]);
    message.extend(call_deltas());
    let body = answer(Kind::Chat).whole(message, "tool_calls", &tally());
    assert_eq!(
        body["choices"][0]["message"],
        json!({"role": "assistant", "content": null, "reasoning_content": "hm",
               "tool_calls": [{"id": "call_7f_0", "type": "function",
                               "function": {"name": "f", "arguments": "{\"a\":1}"}}]})
    );
}

#[test]
fn a_text_answer_is_its_text() {
    let mut message = Message::default();
    message.extend([Delta::Content("abc".to_owned())]);
    let tally = tally();
    assert_eq!(
        answer(Kind::Text).whole(message, "length", &tally),
        json!({"id": "cmpl-7f", "object": "text_completion", "created": 9, "model": "m6",
               "choices": [{"index": 0, "text": "abc", "logprobs": null,
                            "finish_reason": "length"}],
               "usage": tally.usage(), "timings": tally.timings()})
    );
}

/// The chat chunk whose choice is this.
fn chat_chunk(delta: Value, finish_reason: Value) -> Value {
    json!({"id": "chatcmpl-7f", "object": "chat.completion.chunk", "created": 9, "model": "m6",
           "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]})
}

#[test]
fn chat_chunks_carry_one_delta_each() {
    let answer = answer(Kind::Chat);
    let opening = json!({"role": "assistant", "content": ""});
    assert_eq!(answer.opening(), Some(chat_chunk(opening, json!(null))));
    let [start, more, _] = call_deltas();
    for (delta, sent) in [
        (
            Delta::Reasoning("r".to_owned()),
            json!({"reasoning_content": "r"}),
        ),
        (Delta::Content("c".to_owned()), json!({"content": "c"})),
        (
            start,
            json!({"tool_calls": [{"index": 0, "id": "call_7f_0", "type": "function",
                                   "function": {"name": "f"}}]}),
        ),
        (
            more,
            json!({"tool_calls": [{"index": 0, "function": {"arguments": "{\"a\":"}}]}),
        ),
    ] {
        assert_eq!(answer.piece(&delta), chat_chunk(sent, json!(null)));
    }
    assert_eq!(answer.idle(), chat_chunk(json!({}), json!(null)));
    let tally = tally();
    let mut last = chat_chunk(json!({}), json!("stop"));
    last["timings"] = tally.timings();
    assert_eq!(answer.last("stop", &tally), last);
    let mut usage = chat_chunk(json!({}), json!(null));
    usage["choices"] = json!([]);
    usage["usage"] = tally.usage();
    assert_eq!(answer.usage(&tally), usage);
}

#[test]
fn text_chunks_are_small_text_answers() {
    let answer = answer(Kind::Text);
    let chunk = |text: &str, finish_reason: Value| {
        json!({"id": "cmpl-7f", "object": "text_completion", "created": 9, "model": "m6",
               "choices": [{"index": 0, "text": text, "logprobs": null,
                            "finish_reason": finish_reason}]})
    };
    assert_eq!(answer.opening(), None);
    let piece = answer.piece(&Delta::Content("abc".to_owned()));
    assert_eq!(piece, chunk("abc", json!(null)));
    assert_eq!(answer.idle(), chunk("", json!(null)));
    let tally = tally();
    let mut last = chunk("", json!("length"));
    last["timings"] = tally.timings();
    assert_eq!(answer.last("length", &tally), last);
}

#[test]
fn every_answer_has_its_own_id() {
    let [one, other] = [(); 2].map(|()| Answer::new(Kind::Chat, "m6".to_owned()));
    assert_ne!(one.id, other.id);
    assert_eq!(one.id.len(), 32);
    assert!(one.created > 1_700_000_000);
}
