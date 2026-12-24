//! Requests, and answers given whole.

use serde_json::{Value, json};
use splash_server::{Event, FinishReason, Sampling};

use super::common::Step;
use super::*;

/// What the engine is asked for where a request does not say.
const DEFAULTS: Sampling = Sampling {
    temperature: 1.0,
    top_p: 0.95,
    top_k: 20,
    min_p: 0.0,
    repetition_penalty: 1.0,
    presence_penalty: 0.0,
    frequency_penalty: 0.0,
    seed: None,
};

fn choice(body: &Value) -> &Value {
    &body["choices"][0]
}

#[test]
fn a_chat_answer_has_its_reasoning_apart() {
    let served = serve(vec![
        Step::Send(Event::Started { cached_tokens: 5 }),
        said("hm</think>\n\nHel"),
        said("lo<|im_end|>"),
        finished(FinishReason::Stop),
    ]);
    // What `mingo llm` sends.
    let body = json!({"model": "m6", "messages": [{"role": "user", "content": "Hi"}],
                      "chat_template_kwargs": {"enable_thinking": true}});
    let answer = served.post(CHAT, &body);
    assert_eq!(answer.status, 200, "{}", answer.body);
    let answer = answer.json();
    let prompt = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>";
    let prompt = tiny::tokenizer().encode(prompt, true);
    assert!(answer["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert!(answer["created"].as_u64().unwrap() > 1_700_000_000);
    assert_eq!(answer["object"], "chat.completion");
    assert_eq!(answer["model"], "m6");
    assert_eq!(
        answer["choices"],
        json!([{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Hello",
                            "reasoning_content": "hm"}}])
    );
    assert_eq!(
        answer["usage"],
        json!({"prompt_tokens": prompt.len(), "completion_tokens": 11,
               "total_tokens": prompt.len() + 11,
               "prompt_tokens_details": {"cached_tokens": 5},
               "completion_tokens_details": {"reasoning_tokens": 2}})
    );
    assert_eq!(answer["timings"]["predicted_n"], 11);
    let job = served.engine.job();
    assert_eq!(job.sampling, DEFAULTS);
    assert_eq!(job.max_tokens as usize, 4096 - prompt.len());
    assert_eq!(job.prompt, prompt);
}

#[test]
fn a_text_completion_is_raw() {
    let served = serve(vec![
        started(),
        said("a<think>b"),
        finished(FinishReason::Length),
    ]);
    // What the oracle scripts send.
    let body = json!({"model": "local/m6", "prompt": [97, 258, 98], "max_tokens": 3,
                      "temperature": 0, "cache_salt": "x"});
    let answer = served.post(TEXT, &body).json();
    assert!(answer["id"].as_str().unwrap().starts_with("cmpl-"));
    assert_eq!(answer["object"], "text_completion");
    assert_eq!(
        answer["choices"],
        json!([{"index": 0, "text": "a<think>b", "logprobs": null, "finish_reason": "length"}])
    );
    assert_eq!(answer["usage"]["total_tokens"], 6);
    let job = served.engine.job();
    assert_eq!(job.prompt, [97, 258, 98]);
    assert_eq!(job.max_tokens, 3);
    assert_eq!(job.sampling.temperature, 0.0);
    assert_eq!(job.cache_salt.as_deref(), Some("x"));
}

#[test]
fn the_fields_of_a_request_reach_the_engine() {
    let served = serve(saying(&[]));
    let fields = json!({"temperature": 0.5, "top_p": 0.25, "top_k": 7, "min_p": 0.125,
                        "repetition_penalty": 1.5, "presence_penalty": -1, "seed": 9,
                        "frequency_penalty": 2, "max_tokens": 12, "user": "someone",
                        "a field nobody knows": 1});
    let expected = Sampling {
        temperature: 0.5,
        top_p: 0.25,
        top_k: 7,
        min_p: 0.125,
        repetition_penalty: 1.5,
        presence_penalty: -1.0,
        frequency_penalty: 2.0,
        seed: Some(9),
    };
    for (path, body) in [(CHAT, chat(fields.clone())), (TEXT, text(fields))] {
        assert_eq!(served.post(path, &body).status, 200, "{path}");
        assert_eq!(served.engine.job().sampling, expected, "{path}");
        assert_eq!(served.engine.job().max_tokens, 12, "{path}");
    }
}

#[test]
fn null_fields_are_as_good_as_absent() {
    let served = serve(saying(&["ok"]));
    let shared = [
        "stream",
        "stream_options",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "stop",
        "n",
        "logprobs",
        "timeout",
        "max_tokens",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "model",
    ];
    let chat_only = [
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "response_format",
        "max_completion_tokens",
        "reasoning_effort",
        "top_logprobs",
    ];
    let nulls = |names: &[&str]| -> Value {
        let null = |name: &&str| ((*name).to_owned(), Value::Null);
        Value::Object(names.iter().map(null).collect())
    };
    let mut body = chat(nulls(&shared));
    merge(&mut body, nulls(&chat_only));
    let answer = served.post(CHAT, &body).json();
    assert_eq!(choice(&answer)["message"]["content"], "ok");
    let body = text(nulls(&shared));
    assert_eq!(choice(&served.post(TEXT, &body).json())["text"], "ok");
    assert_eq!(served.engine.job().sampling, DEFAULTS);
    assert_eq!(served.engine.job().max_tokens, 16);
}

#[test]
fn a_text_prompt_is_a_string_or_tokens() {
    let served = serve(saying(&[]));
    for (prompt, tokens) in [
        (json!("a<|im_end|>"), vec![97, 258]),
        (json!([0, 262]), vec![0, 262]),
    ] {
        let answer = served.post(TEXT, &text(json!({"prompt": prompt})));
        assert_eq!(answer.status, 200, "{prompt}");
        assert_eq!(served.engine.job().prompt, tokens);
    }
    let shape = "prompt must be one string or one array of token ids";
    let vocabulary = "prompt token ids must be in the vocabulary";
    let empty = "prompt must not be empty";
    for (prompt, message) in [
        (json!([263]), vocabulary),
        (json!([-1]), vocabulary),
        (json!([1u64 << 32]), vocabulary),
        (json!([1, true]), shape),
        (json!([1, 2.0]), shape),
        (json!([[1, 2]]), shape),
        (json!(["a", "b"]), shape),
        (json!([1, "a"]), shape),
        (json!(3), shape),
        (json!(null), shape),
        (json!(""), empty),
        (json!([]), empty),
    ] {
        let answer = served.post(TEXT, &text(json!({"prompt": prompt})));
        assert_eq!(answer.status, 400, "{prompt}");
        assert_eq!(answer.json()["error"]["message"], message, "{prompt}");
    }
    assert_eq!(served.engine.job_count(), 2);
}

#[test]
fn a_prompt_must_fit_the_context() {
    let served = serve(saying(&[]));
    let long = |length| text(json!({"prompt": "x".repeat(length)}));
    assert_eq!(served.post(TEXT, &long(4095)).status, 200);
    assert_eq!(served.engine.job().max_tokens, 1);
    let content = "x".repeat(4096);
    let chat = chat(json!({"messages": [{"role": "user", "content": content}]}));
    for (path, body) in [(TEXT, long(4096)), (CHAT, chat)] {
        let answer = served.post(path, &body);
        assert_eq!(answer.status, 400);
        let error = &answer.json()["error"];
        assert_eq!(error["code"], "context_length_exceeded");
        assert_eq!(error["type"], "invalid_request_error");
        let message = error["message"].as_str().unwrap();
        assert!(
            message.ends_with("> 4095 maximum input tokens"),
            "{message}"
        );
    }
}

#[test]
fn what_cannot_be_answered_never_reaches_the_engine() {
    let served = serve(saying(&[]));
    let offered = |fields: Value| {
        let mut body = chat(json!({"tools": tools()}));
        merge(&mut body, fields);
        body
    };
    for (path, body, status) in [
        (CHAT, chat(json!({"model": "other"})), 404),
        (TEXT, text(json!({"model": "other"})), 404),
        (CHAT, chat(json!({"messages": []})), 400),
        (CHAT, chat(json!({"messages": "Hi"})), 400),
        (CHAT, chat(json!({"temperature": 3})), 400),
        (CHAT, chat(json!({"n": 2})), 400),
        (CHAT, chat(json!({"stream": 1})), 400),
        (CHAT, chat(json!({"max_tokens": 0})), 400),
        (CHAT, chat(json!({"tool_choice": "required"})), 400),
        // These need a grammar.
        (CHAT, offered(json!({"tool_choice": "required"})), 400),
        (
            CHAT,
            chat(json!({"response_format": {"type": "json_object"}})),
            400,
        ),
        (TEXT, text(json!({"echo": true})), 400),
        (TEXT, text(json!({"stop": ["a", "b", "c", "d", "e"]})), 400),
        (TEXT, json!([1]), 400),
    ] {
        let answer = served.post(path, &body);
        assert_eq!(answer.status, status, "{body}");
        assert!(answer.json()["error"]["message"].is_string(), "{body}");
    }
    assert_eq!(served.engine.job_count(), 0);
}

#[test]
fn calls_are_given_whole() {
    let calls = format!("Now:\n{}{}", call("text", "a \"b\""), call("count", "3"));
    let served = serve(saying(&[&calls]));
    let answer = served
        .post(
            CHAT,
            &chat(json!({"tools": tools(), "tool_choice": "auto"})),
        )
        .json();
    let choice = choice(&answer);
    assert_eq!(choice["finish_reason"], "tool_calls");
    let message = &choice["message"];
    assert!(message["content"].as_str().unwrap().starts_with("Now:"));
    let calls = message["tool_calls"].as_array().expect("calls");
    assert_eq!(calls.len(), 2);
    assert_ne!(calls[0]["id"], calls[1]["id"]);
    for (call, arguments) in calls
        .iter()
        .zip([r#"{"text":"a \"b\""}"#, r#"{"count":3}"#])
    {
        assert!(call["id"].as_str().unwrap().starts_with("call_"));
        assert_eq!(call["type"], "function");
        assert_eq!(call["function"]["name"], "find");
        let given: Value =
            serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(given, serde_json::from_str::<Value>(arguments).unwrap());
    }
    assert!(answer["usage"]["completion_tokens"].as_u64().unwrap() > 10);
}

#[test]
fn a_call_alone_leaves_the_content_null() {
    let served = serve(saying(&[&call("count", "3")]));
    let answer = served.post(CHAT, &chat(json!({"tools": tools()}))).json();
    assert_eq!(choice(&answer)["message"]["content"], Value::Null);
}

#[test]
fn a_call_no_tool_was_offered_for_is_text() {
    let written = call("count", "3");
    let served = serve(saying(&[&written]));
    for fields in [json!({}), json!({"tools": tools(), "tool_choice": "none"})] {
        let answer = served.post(CHAT, &chat(fields)).json();
        assert_eq!(choice(&answer)["finish_reason"], "stop");
        assert_eq!(choice(&answer)["message"]["content"], written);
        assert_eq!(choice(&answer)["message"].get("tool_calls"), None);
    }
}

#[test]
fn a_call_the_limit_cuts_is_not_given() {
    let served = serve(vec![
        started(),
        said("<tool_call>\n<function=find>\n<parameter=text>\nab"),
        finished(FinishReason::Length),
    ]);
    let answer = served.post(CHAT, &chat(json!({"tools": tools()}))).json();
    assert_eq!(choice(&answer)["finish_reason"], "length");
    assert_eq!(choice(&answer)["message"].get("tool_calls"), None);
}

#[test]
fn a_stop_ends_the_answer_and_the_job() {
    // The engine never ends by itself.
    let served = serve(vec![
        started(),
        said("first se"),
        said("cond third"),
        Step::UntilCancelled,
    ]);
    for (path, body) in [
        (CHAT, chat(json!({"stop": "second"}))),
        (TEXT, text(json!({"stop": ["nothing", "second"]}))),
    ] {
        let answer = served.post(path, &body).json();
        let choice = choice(&answer);
        let text = choice.get("text").unwrap_or(&choice["message"]["content"]);
        assert_eq!(text, "first ", "{path}");
        assert_eq!(choice["finish_reason"], "stop");
        // Up to the token that completes the stop.
        assert_eq!(answer["usage"]["completion_tokens"], 12);
        served.engine.await_cancel();
    }
}

#[test]
fn a_stop_in_a_call_undoes_only_that_call() {
    let first = call("count", "1");
    let cut = "<tool_call>\n<function=find>\n<parameter=text>\na STOP";
    let after = format!("{first} STOP");
    let second = format!("{first}{cut}");
    for (written, reason, count) in [
        (cut, "stop", 0),
        (after.as_str(), "tool_calls", 1),
        (second.as_str(), "stop", 1),
    ] {
        let served = serve(vec![started(), said(written), Step::UntilCancelled]);
        let body = chat(json!({"tools": tools(), "stop": "STOP"}));
        let answer = served.post(CHAT, &body).json();
        assert_eq!(choice(&answer)["finish_reason"], reason, "{written}");
        let calls = choice(&answer)["message"]["tool_calls"].as_array();
        assert_eq!(calls.map_or(0, Vec::len), count, "{written}");
    }
}
