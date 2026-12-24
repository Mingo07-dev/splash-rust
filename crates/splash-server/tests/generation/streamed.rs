//! Answers streamed as they are generated.

use serde_json::{Value, json};
use splash_server::{Event, FinishReason};

use super::common::{Step, begin, read_answer, read_until};
use super::*;

fn choices(events: &[Value]) -> Vec<&Value> {
    let choices = events.iter().filter_map(|event| event["choices"].get(0));
    choices.collect()
}

fn deltas(events: &[Value]) -> Vec<&Value> {
    let deltas = choices(events).into_iter();
    deltas.map(|choice| &choice["delta"]).collect()
}

/// The text of every `field` put together.
fn joined(parts: &[&Value], field: &str) -> String {
    let texts = parts.iter().filter_map(|part| part[field].as_str());
    texts.collect()
}

/// The parts of the calls, each with its index.
fn call_parts(events: &[Value]) -> Vec<&Value> {
    let parts = deltas(events).into_iter();
    parts
        .filter_map(|delta| delta["tool_calls"].get(0))
        .collect()
}

fn arguments(events: &[Value], index: usize) -> String {
    let parts = call_parts(events).into_iter();
    parts
        .filter(|part| part["index"] == index)
        .filter_map(|part| part["function"]["arguments"].as_str())
        .collect()
}

/// Why the answer ended, which only its last choice says.
fn reason(events: &[Value]) -> &str {
    let choices = choices(events);
    let (last, earlier) = choices.split_last().expect("choices");
    assert!(
        earlier
            .iter()
            .all(|choice| choice["finish_reason"].is_null())
    );
    last["finish_reason"].as_str().expect("a reason")
}

#[test]
fn a_chat_comes_in_chunks_of_one_answer() {
    let served = serve(saying(&["h", "m</think>", "\n\nHel", "lo"]));
    let body = json!({"messages": [{"role": "user", "content": "Hi"}], "stream": true});
    let answer = served.post(CHAT, &body);
    assert_eq!(answer.status, 200);
    for header in [
        "Content-Type: text/event-stream",
        "Cache-Control: no-cache",
        "Connection: close",
    ] {
        assert!(answer.head.contains(header), "{}", answer.head);
    }
    assert!(!answer.head.contains("Content-Length"));
    let events = answer.events();
    let named = |event: &Value| {
        assert_eq!(event["object"], "chat.completion.chunk");
        assert_eq!(event["model"], "m6");
        assert_eq!(event["id"], events[0]["id"]);
        assert_eq!(event["created"], events[0]["created"]);
        assert_eq!(event.get("usage"), None);
    };
    events.iter().for_each(named);
    assert!(events[0]["id"].as_str().unwrap().starts_with("chatcmpl-"));
    let deltas = deltas(&events);
    assert_eq!(*deltas[0], json!({"role": "assistant", "content": ""}));
    assert_eq!(**deltas.last().unwrap(), json!({}));
    assert_eq!(joined(&deltas, "reasoning_content"), "hm");
    assert_eq!(joined(&deltas, "content"), "Hello");
    assert_eq!(reason(&events), "stop");
    assert_eq!(events.last().unwrap()["timings"]["predicted_n"], 10);
}

#[test]
fn the_counts_follow_the_last_choice_when_asked() {
    let served = serve(vec![
        Step::Send(Event::Started { cached_tokens: 2 }),
        said("abc"),
        finished(FinishReason::Length),
    ]);
    let fields = json!({"stream": true, "stream_options": {"include_usage": true}});
    for (path, body) in [(CHAT, chat(fields.clone())), (TEXT, text(fields))] {
        let events = served.post(path, &body).events();
        let (last, earlier) = events.split_last().unwrap();
        assert_eq!(last["choices"], json!([]), "{path}");
        assert_eq!(last["id"], events[0]["id"]);
        assert_eq!(last["usage"]["completion_tokens"], 3);
        assert_eq!(
            last["usage"]["prompt_tokens_details"]["cached_tokens"], 2,
            "{path}"
        );
        assert!(earlier.iter().all(|event| event.get("usage").is_none()));
        assert_eq!(reason(earlier), "length");
        assert!(earlier.last().unwrap()["timings"].is_object());
    }
    let fields = json!({"stream": true, "stream_options": null});
    let events = served.post(CHAT, &chat(fields)).events();
    assert_eq!(reason(&events), "length");
}

#[test]
fn a_text_comes_in_chunks() {
    let served = serve(saying(&["ab", "<think>", "c"]));
    let answer = served.post(TEXT, &text(json!({"stream": true})));
    let events = answer.events();
    let choices = choices(&events);
    assert_eq!(
        *choices[0],
        json!({"index": 0, "text": "a", "logprobs": null, "finish_reason": null})
    );
    assert_eq!(joined(&choices, "text"), "ab<think>c");
    assert_eq!(reason(&events), "stop");
    assert!(
        events
            .iter()
            .all(|event| event["object"] == "text_completion")
    );
}

#[test]
fn a_character_is_sent_once_it_is_whole() {
    let bytes = "è".as_bytes();
    let half = |byte: u8| Step::Send(Event::Tokens(vec![byte.into()]));
    let mut script = vec![started(), half(bytes[0])];
    script.extend([half(bytes[1]), finished(FinishReason::Stop)]);
    let served = serve(script);
    // The tiny tokenizer's ids are the bytes.
    let events = served.post(TEXT, &text(json!({"stream": true}))).events();
    assert_eq!(joined(&choices(&events), "text"), "è");
}

#[test]
fn calls_come_in_parts() {
    let calls = [call("text", "some words"), call("count", "12")];
    let served = serve(saying(&["Now", &calls[0], &calls[1]]));
    let body = chat(json!({"stream": true, "tools": tools()}));
    let events = served.post(CHAT, &body).events();
    let parts = call_parts(&events);
    let openings: Vec<_> = parts
        .iter()
        .filter(|part| part.get("id").is_some())
        .collect();
    assert_eq!(openings.len(), 2);
    for (index, opening) in openings.iter().enumerate() {
        assert_eq!(opening["index"], index);
        assert_eq!(opening["type"], "function");
        assert_eq!(opening["function"], json!({"name": "find"}));
    }
    assert_ne!(openings[0]["id"], openings[1]["id"]);
    let given = [0, 1].map(|index| {
        let arguments = arguments(&events, index);
        serde_json::from_str::<Value>(&arguments).expect("whole JSON")
    });
    assert_eq!(given, [json!({"text": "some words"}), json!({"count": 12})]);
    assert_eq!(reason(&events), "tool_calls");
}

#[test]
fn a_call_the_limit_cuts_stays_as_far_as_it_came() {
    let served = serve(vec![
        started(),
        said("<tool_call>\n<function=find>\n<parameter=text>\nsome wor"),
        finished(FinishReason::Length),
    ]);
    let body = chat(json!({"stream": true, "tools": tools()}));
    let events = served.post(CHAT, &body).events();
    assert_eq!(call_parts(&events)[0]["function"]["name"], "find");
    assert!(arguments(&events, 0).starts_with(r#"{"text":"some"#));
    assert_eq!(reason(&events), "length");
}

#[test]
fn a_stop_is_never_sent_nor_what_follows() {
    let served = serve(vec![
        started(),
        said("first se"),
        said("cond third"),
        Step::UntilCancelled,
    ]);
    let fields = json!({"stream": true, "stop": "second"});
    let events = served.post(CHAT, &chat(fields)).events();
    assert_eq!(joined(&deltas(&events), "content"), "first ");
    assert_eq!(reason(&events), "stop");
    served.engine.await_cancel();
}

#[test]
fn what_is_generated_is_sent_at_once() {
    let served = serve(vec![
        started(),
        said("Hel"),
        said("lo<tool_call>\n<function=find>\n<parameter=text>\nsome wordZ"),
        Step::UntilCancelled,
    ]);
    let body = chat(json!({"stream": true, "tools": tools()}));
    let mut stream = begin(served.address, CHAT, &body);
    // Each token of the tiny tokenizer is a byte, and a chunk of its own.
    read_until(&mut stream, r#""arguments":"Z""#);
    drop(stream);
    served.engine.await_cancel();
}

/// The comment that opens a stream before its answer begins.
const COMMENT: &str = ": splash-keepalive\n\n";

#[test]
fn a_waiting_client_hears_that_the_server_is_there() {
    // A prompt that waits its turn, one that is read, and an argument that is
    // sent only once it is whole.
    let served = serve(vec![
        wait(2600),
        started(),
        wait(2600),
        said("<tool_call>\n<function=find>\n<parameter=count>\n1"),
        wait(2600),
        said("2\n</parameter>\n</function>\n</tool_call>"),
        finished(FinishReason::Stop),
    ]);
    let body = chat(json!({"stream": true, "tools": tools()}));
    let answer = served.post(CHAT, &body);
    assert!(answer.body.starts_with(COMMENT), "{}", answer.body);
    assert_eq!(answer.body.matches(COMMENT).count(), 1);
    let events = answer.events();
    let deltas = deltas(&events);
    assert_eq!(deltas[0]["role"], "assistant");
    assert_eq!(*deltas[1], json!({}));
    // The last is the end's.
    let idle = deltas.iter().filter(|delta| **delta == &json!({})).count();
    assert_eq!(idle, 3, "{}", answer.body);
    assert_eq!(arguments(&events, 0), r#"{"count":12}"#);
    assert_eq!(reason(&events), "tool_calls");
}

#[test]
fn a_client_that_hears_something_needs_no_sign_of_life() {
    let mut script = vec![started()];
    for piece in ["a", "b", "c"] {
        script.extend([wait(1000), said(piece)]);
    }
    script.push(finished(FinishReason::Stop));
    let served = serve(script);
    let answer = served.post(TEXT, &text(json!({"stream": true})));
    assert!(!answer.body.contains(COMMENT));
    assert_eq!(answer.events().len(), 4, "{}", answer.body);
}

#[test]
fn a_whole_answer_has_no_signs_of_life() {
    let served = serve(vec![
        wait(2600),
        started(),
        said("a"),
        finished(FinishReason::Stop),
    ]);
    let mut stream = begin(served.address, CHAT, &chat(json!({})));
    let answer = read_answer(&mut stream);
    assert_eq!(answer.status, 200);
    assert_eq!(answer.json()["choices"][0]["message"]["content"], "a");
}
