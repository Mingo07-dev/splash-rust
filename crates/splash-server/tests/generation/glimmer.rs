//! Requests to a model that chats as Muse Glimmer does.
//!
//! Cases in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! dev/tests/server/test_chat_formats.py (Apache-2.0; see NOTICE).

use serde_json::json;

use super::common::Step;
use super::*;

/// A model that says `text` and ends its answer, each token by itself.
fn saying_tokens(text: &str) -> Vec<Step> {
    let tokens = tiny::glimmer_tokenizer().encode(text, true);
    let tokens = tokens
        .into_iter()
        .map(|id| Step::Send(Event::Tokens(vec![id])));
    [started()]
        .into_iter()
        .chain(tokens)
        .chain([finished(FinishReason::Stop)])
        .collect()
}

/// A question with `fields` besides.
pub(super) fn question(fields: Value) -> Value {
    let mut body = json!({"messages": [{"role": "user", "content": "Hi"}]});
    merge(&mut body, fields);
    body
}

/// The fields of every delta put together, as one message would hold them.
pub(super) fn streamed(served: &Served, mut body: Value) -> Value {
    body["stream"] = json!(true);
    body["stream_options"] = json!({"include_usage": true});
    let answer = served.post(CHAT, &body);
    assert_eq!(answer.status, 200, "{}", answer.body);
    let events = answer.events();
    let mut whole = json!({"usage": events.last().expect("events")["usage"]});
    for event in &events {
        let delta = &event["choices"][0]["delta"];
        for field in ["reasoning_content", "content"] {
            if let Some(text) = delta[field].as_str() {
                let told = whole[field].as_str().unwrap_or_default().to_owned();
                whole[field] = json!(told + text);
            }
        }
        let call = &delta["tool_calls"][0]["function"];
        for field in ["name", "arguments"] {
            if let Some(text) = call[field].as_str() {
                let told = whole[field].as_str().unwrap_or_default().to_owned();
                whole[field] = json!(told + text);
            }
        }
    }
    whole
}

const REASONED: &str = " to=self<|message|>hm<|eom|><|start|>assistant to=user<|message|>Hello";
const CALLED: &str = " to=self<|message|>hm<|eom|>\
    <|start|>assistant to=commentary<|message|>Let me see.<|eom|>\
    <|start|>assistant to=find<|message|><atem:function_calls>\n<atem:invoke name=\"find\">\n\
    <atem:parameter name=\"text\">a\nb</atem:parameter>\n\
    <atem:parameter name=\"count\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
const ARGUMENTS: &str = r#"{"text":"a\nb","count":3}"#;

#[test]
fn an_answer_has_its_reasoning_apart() {
    let served = serve_glimmer(saying_tokens(REASONED));
    let answer = served.post(CHAT, &question(json!({}))).json();
    assert_eq!(
        answer["choices"],
        json!([{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Hello",
                            "reasoning_content": "hm"}}])
    );
    let reasoning = json!({"reasoning_tokens": 2});
    assert_eq!(answer["usage"]["completion_tokens_details"], reasoning);

    let whole = streamed(&served, question(json!({"reasoning_effort": "low"})));
    assert_eq!(whole["reasoning_content"], "hm");
    assert_eq!(whole["content"], "Hello");
    assert_eq!(whole["usage"]["completion_tokens_details"], reasoning);
    // Whether it reasons is the model's own choice.
    let lines = served.log.all();
    let started = |effort: &str| {
        let start = lines.iter().filter(|line| line.starts_with("Started"));
        let ends = start.filter(|line| line.ends_with(&format!(" · cached 0 · effort {effort}")));
        ends.count()
    };
    assert_eq!((started("absent"), started("low")), (1, 1), "{lines:?}");
}

#[test]
fn a_call_is_given_with_what_is_said_beside_it() {
    let served = serve_glimmer(saying_tokens(CALLED));
    let body = question(json!({"tools": tools()}));
    let answer = served.post(CHAT, &body).json();
    let choice = &answer["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["content"], "Let me see.");
    let function = &choice["message"]["tool_calls"][0]["function"];
    assert_eq!(*function, json!({"name": "find", "arguments": ARGUMENTS}));

    let whole = streamed(&served, body);
    assert_eq!(whole["content"], "Let me see.");
    assert_eq!(
        (&whole["name"], &whole["arguments"]),
        (&json!("find"), &json!(ARGUMENTS))
    );
}

#[test]
fn reasoning_nobody_asked_for_is_counted_and_not_given() {
    let served = serve_glimmer(saying_tokens(CALLED));
    for off in [
        json!({"reasoning_effort": "none", "tools": tools()}),
        json!({"enable_thinking": false, "tools": tools()}),
        json!({"chat_template_kwargs": {"enable_thinking": false}, "tools": tools()}),
    ] {
        let answer = served.post(CHAT, &question(off.clone())).json();
        let message = &answer["choices"][0]["message"];
        assert!(message.get("reasoning_content").is_none(), "{message}");
        assert_eq!(message["content"], "Let me see.");
        let whole = streamed(&served, question(off));
        assert!(whole.get("reasoning_content").is_none(), "{whole}");
        assert_eq!(whole["arguments"], ARGUMENTS);
        for usage in [&answer["usage"], &whole["usage"]] {
            assert_eq!(usage["completion_tokens_details"]["reasoning_tokens"], 2);
        }
        // The prompt leaves the first message to the model.
        let start = tiny::glimmer_tokenizer().encode("<|start|>assistant", true);
        assert!(served.engine.job().prompt.ends_with(&start));
    }
}

#[test]
fn an_answer_without_reasoning_is_opened_by_the_prompt() {
    let served = serve_glimmer(saying_tokens("Hello"));
    for off in [
        json!({"reasoning_effort": "none"}),
        json!({"enable_thinking": false}),
        json!({"reasoning_effort": "none", "tools": tools(), "tool_choice": "none"}),
    ] {
        let answer = served.post(CHAT, &question(off)).json();
        let message = json!({"role": "assistant", "content": "Hello"});
        assert_eq!(answer["choices"][0]["message"], message);
        let opened = "<|start|>assistant to=user<|message|>";
        let opened = tiny::glimmer_tokenizer().encode(opened, true);
        assert!(served.engine.job().prompt.ends_with(&opened));
    }
}

#[test]
fn a_text_completion_holds_no_tags_of_messages() {
    let served = serve_glimmer(saying_tokens(REASONED));
    let answer = served.post(TEXT, &text(json!({}))).json();
    assert_eq!(
        answer["choices"][0]["text"],
        " to=selfhmassistant to=userHello"
    );
}

#[test]
fn tokens_are_drawn_as_the_model_was_made_for() {
    let served = serve_glimmer(saying(&[]));
    let sampling = |path: &str, body: Value| {
        assert_eq!(served.post(path, &body).status, 200, "{path}");
        served.engine.job().sampling
    };
    for (path, body) in [(CHAT, chat(json!({}))), (TEXT, text(json!({})))] {
        let drawn = sampling(path, body);
        assert_eq!((drawn.temperature, drawn.top_p), (1.0, 0.95), "{path}");
        assert_eq!(drawn.top_k, 64, "{path}");
    }
    assert_eq!(sampling(CHAT, chat(json!({"top_k": 20}))).top_k, 20);
}

#[test]
fn a_text_completion_begins_with_the_models_first_token() {
    let served = serve_glimmer(saying(&[]));
    for (prompt, tokens) in [
        (json!("ab"), vec![256, 97, 98]),
        (json!("<|begin_of_text|>ab"), vec![256, 97, 98]),
        // Ids are taken as they are.
        (json!([97, 98]), vec![97, 98]),
    ] {
        let answer = served.post(TEXT, &json!({"prompt": prompt}));
        assert_eq!(answer.status, 200, "{}", answer.body);
        assert_eq!(served.engine.job().prompt, tokens, "{prompt}");
    }
}
