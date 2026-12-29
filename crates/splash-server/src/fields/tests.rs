//! Cases in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! dev/tests/server/test_sampling.py, test_output_budget.py,
//! test_chat_completions.py and test_text_completions.py (Apache-2.0; see
//! NOTICE).

use std::time::Duration;

use serde_json::{Value, json};

use super::*;
use crate::chat::ChatFormat;
use crate::engine::Sampling;

fn fields(body: &Value) -> &Map<String, Value> {
    body.as_object().expect("an object")
}

fn generation(body: &Map<String, Value>) -> Result<Generation, ApiError> {
    super::generation(body, &ChatFormat::Qwen4.default_sampling())
}

fn sampling(body: Value) -> Sampling {
    generation(fields(&body)).expect("accepted").sampling
}

fn refused<T>(result: Result<T, ApiError>) -> String {
    let error = result.map(|_| ()).expect_err("must be refused");
    assert_eq!((error.status, error.code), (400, "invalid_request_error"));
    error.message
}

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

#[test]
fn a_family_draws_from_its_own_most_likely_tokens() {
    assert_eq!(ChatFormat::Qwen4.default_sampling(), DEFAULTS);
    let glimmer = Sampling {
        top_k: 64,
        ..DEFAULTS
    };
    assert_eq!(ChatFormat::Glimmer.default_sampling(), glimmer);
    let nemochonk = Sampling {
        top_p: 1.0,
        top_k: 0,
        min_p: 0.005,
        ..DEFAULTS
    };
    assert_eq!(ChatFormat::NemoChonk.default_sampling(), nemochonk);
}

#[test]
fn an_absent_or_null_field_takes_the_models_default() {
    assert_eq!(sampling(json!({})), DEFAULTS);
    let nulls = json!({"temperature": null, "top_p": null, "top_k": null, "min_p": null,
                       "repetition_penalty": null, "presence_penalty": null,
                       "frequency_penalty": null, "seed": null, "stop": null,
                       "logit_bias": null, "ignore_eos": null, "priority": null,
                       "cache_salt": null, "thinking_token_budget": null, "timeout": null});
    let read = generation(fields(&nulls)).unwrap();
    assert_eq!(read.sampling, DEFAULTS);
    assert!(read.stops.is_empty());
    assert_eq!(read.timeout, None);
}

#[test]
fn numbers_in_their_ranges_reach_the_engine() {
    let given = sampling(
        json!({"temperature": 0.5, "top_p": 1, "top_k": 7, "min_p": 1,
                                "repetition_penalty": 1.5, "presence_penalty": -2,
                                "frequency_penalty": 2.0, "seed": 9}),
    );
    let expected = Sampling {
        temperature: 0.5,
        top_p: 1.0,
        top_k: 7,
        min_p: 1.0,
        repetition_penalty: 1.5,
        presence_penalty: -2.0,
        frequency_penalty: 2.0,
        seed: Some(9),
    };
    assert_eq!(given, expected);
    let tiny = sampling(json!({"repetition_penalty": 1e-40}));
    assert!(tiny.repetition_penalty > 0.0);
}

#[test]
fn a_temperature_too_low_to_divide_by_is_raised() {
    for low in [1e-46, 1e-40, 2f64.powi(-126), 0.005, 0.01] {
        assert_eq!(sampling(json!({"temperature": low})).temperature, 0.01);
    }
    assert_eq!(sampling(json!({"temperature": 0})).temperature, 0.0);
    assert_eq!(sampling(json!({"temperature": 2})).temperature, 2.0);
}

#[test]
fn numbers_out_of_their_ranges_are_refused() {
    let temperature = "temperature must be a number in [0, 2]";
    let top_p = "top_p must be a number in (0, 1]";
    let min_p = "min_p must be a number in [0, 1]";
    let presence = "presence_penalty must be a number in [-2, 2]";
    let frequency = "frequency_penalty must be a number in [-2, 2]";
    let repetition = "repetition_penalty must be a positive number";
    for (body, message) in [
        (json!({"temperature": 2.5}), temperature),
        (json!({"temperature": -0.5}), temperature),
        (json!({"temperature": 1e300}), temperature),
        (json!({"temperature": "1"}), temperature),
        (json!({"top_p": 0}), top_p),
        (json!({"top_p": 1e-46}), top_p),
        (json!({"top_p": 1.5}), top_p),
        (json!({"min_p": 1.5}), min_p),
        (json!({"min_p": -0.1}), min_p),
        (json!({"min_p": "0.1"}), min_p),
        (json!({"min_p": true}), min_p),
        (json!({"presence_penalty": 2.5}), presence),
        (json!({"presence_penalty": false}), presence),
        (json!({"frequency_penalty": -3}), frequency),
        (json!({"frequency_penalty": "1"}), frequency),
        (json!({"repetition_penalty": 0}), repetition),
        (json!({"repetition_penalty": -1}), repetition),
        (json!({"repetition_penalty": 1e-46}), repetition),
        (json!({"repetition_penalty": 1e39}), repetition),
        (json!({"repetition_penalty": true}), repetition),
    ] {
        assert_eq!(refused(generation(fields(&body))), message, "{body}");
    }
}

#[test]
fn a_top_k_of_0_or_minus_1_keeps_every_token() {
    for (given, sent) in [
        (json!(-1), 0),
        (json!(0), 0),
        (json!(1), 1),
        (json!(1u64 << 40), u32::MAX),
    ] {
        assert_eq!(sampling(json!({"top_k": given})).top_k, sent, "{given}");
    }
    for bad in [json!(-2), json!(2.5), json!(true), json!("20")] {
        assert_eq!(
            refused(generation(fields(&json!({"top_k": bad})))),
            "top_k must be 0 or -1 (disabled) or a positive integer"
        );
    }
}

#[test]
fn a_seed_is_any_64_bits_and_minus_1_a_random_one() {
    for (given, sent) in [
        (json!(-1), None),
        (json!(0), Some(0)),
        (json!(-2), Some(u64::MAX - 1)),
        (json!(i64::MIN), Some(1 << 63)),
        (json!(u64::MAX), Some(u64::MAX)),
    ] {
        assert_eq!(sampling(json!({"seed": given})).seed, sent, "{given}");
    }
    let past: Value = serde_json::from_str("18446744073709551616").unwrap();
    for bad in [json!(1.5), json!("1"), json!(true), past] {
        assert_eq!(
            refused(generation(fields(&json!({"seed": bad})))),
            "seed must be a 64-bit integer"
        );
    }
}

#[test]
fn up_to_four_stops_are_taken() {
    let stops = |stop: Value| generation(fields(&json!({"stop": stop}))).map(|read| read.stops);
    assert_eq!(stops(json!("end")).unwrap(), ["end"]);
    assert_eq!(stops(json!(["a", "b"])).unwrap(), ["a", "b"]);
    assert!(stops(json!([])).unwrap().is_empty());
    assert_eq!(stops(json!("à".repeat(16_384))).unwrap().len(), 1);
    for bad in [json!(""), json!(3), json!(["x", ""]), json!(["x", 1])] {
        assert_eq!(
            refused(stops(bad)),
            "stop must be a string or up to four strings"
        );
    }
    assert_eq!(
        refused(stops(json!(["x", "x", "x", "x", "x"]))),
        "stop must be up to four strings"
    );
    assert_eq!(
        refused(stops(json!("x".repeat(16_385)))),
        "each of stop must be at most 16384 characters"
    );
}

#[test]
fn what_the_engine_cannot_do_is_refused_and_what_changes_nothing_is_not() {
    for harmless in [
        json!({"logit_bias": {}}),
        json!({"ignore_eos": false}),
        json!({"priority": "background"}),
        json!({"cache_salt": "a"}),
        json!({"thinking_token_budget": -1}),
        json!({"user": "someone", "store": false, "unheard_of": [1]}),
    ] {
        assert!(generation(fields(&harmless)).is_ok(), "{harmless}");
    }
    for (body, message) in [
        (
            json!({"logit_bias": {"1": 2}}),
            "logit_bias is not supported",
        ),
        (json!({"ignore_eos": 1}), "ignore_eos must be a boolean"),
        (json!({"ignore_eos": true}), "ignore_eos is not supported"),
        (
            json!({"priority": "high"}),
            "priority must be foreground, normal, or background",
        ),
        (
            json!({"cache_salt": ""}),
            "cache_salt must be a non-empty string",
        ),
        (
            json!({"thinking_token_budget": -2}),
            "thinking_token_budget must be a non-negative integer or -1 for no cap",
        ),
        (
            json!({"thinking_token_budget": 100}),
            "thinking_token_budget is not supported",
        ),
        (json!({"timeout": 0}), "timeout must be positive"),
        (json!({"timeout": "9"}), "timeout must be positive"),
    ] {
        assert_eq!(refused(generation(fields(&body))), message, "{body}");
    }
}

#[test]
fn a_timeout_is_in_seconds() {
    let timeout = |seconds: Value| {
        let body = json!({"timeout": seconds});
        generation(fields(&body)).unwrap().timeout
    };
    assert_eq!(timeout(json!(1.5)), Some(Duration::from_millis(1500)));
    assert_eq!(timeout(json!(1e300)), None);
}

#[test]
fn an_answer_is_streamed_when_asked() {
    let read = |body: Value| delivery(fields(&body)).unwrap();
    let whole = Delivery {
        stream: false,
        include_usage: false,
    };
    assert_eq!(read(json!({})), whole);
    assert_eq!(read(json!({"stream": null, "stream_options": null})), whole);
    assert_eq!(read(json!({"return_progress": false})), whole);
    let with_usage = json!({"stream": true, "stream_options": {"include_usage": true}});
    assert_eq!(
        read(with_usage),
        Delivery {
            stream: true,
            include_usage: true
        }
    );
    assert!(!read(json!({"stream": true, "stream_options": {}})).include_usage);
    for (body, message) in [
        (json!({"stream": "true"}), "stream must be a boolean"),
        (json!({"stream_options": 1}), "invalid streaming options"),
        (
            json!({"stream": true, "stream_options": {"include_usage": 1}}),
            "invalid streaming options",
        ),
        (
            json!({"stream": true, "return_progress": true}),
            "return_progress is not supported",
        ),
        (
            json!({"return_progress": 1}),
            "return_progress must be a boolean",
        ),
    ] {
        assert_eq!(refused(delivery(fields(&body))), message, "{body}");
    }
}

#[test]
fn a_chat_answer_may_take_the_context_the_prompt_leaves() {
    let budget = |body: Value| chat_budget(fields(&body), 2, 10);
    assert_eq!(budget(json!({})).unwrap(), 8);
    assert_eq!(budget(json!({"max_tokens": null})).unwrap(), 8);
    assert_eq!(budget(json!({"max_tokens": 3})).unwrap(), 3);
    assert_eq!(budget(json!({"max_tokens": 1u64 << 40})).unwrap(), 8);
    let both = json!({"max_tokens": 3, "max_completion_tokens": 4});
    assert_eq!(budget(both).unwrap(), 4);
    for bad in [json!(0), json!(-1), json!(1.5), json!(true), json!("3")] {
        assert_eq!(
            refused(budget(json!({"max_tokens": bad}))),
            "max_tokens must be a positive integer"
        );
    }
    assert_eq!(
        refused(budget(json!({"max_completion_tokens": 0, "max_tokens": 3}))),
        "max_completion_tokens must be a positive integer"
    );
}

#[test]
fn a_text_completion_is_short_unless_asked() {
    let budget = |body: Value, prompt| text_budget(fields(&body), prompt, 100);
    assert_eq!(budget(json!({}), 2).unwrap(), 16);
    assert_eq!(budget(json!({}), 95).unwrap(), 5);
    assert_eq!(budget(json!({"max_tokens": 50}), 2).unwrap(), 50);
    let ignored = json!({"max_completion_tokens": 50});
    assert_eq!(budget(ignored, 2).unwrap(), 16);
}

#[test]
fn a_prompt_must_leave_room_for_a_token() {
    assert_eq!(chat_budget(&Map::new(), 9, 10).unwrap(), 1);
    for length in [10, 11] {
        let error = text_budget(&Map::new(), length, 10).unwrap_err();
        assert_eq!((error.status, error.code), (400, "context_length_exceeded"));
        assert_eq!(
            error.message,
            format!("prompt exceeds the context window: {length} tokens > 9 maximum input tokens")
        );
    }
}

#[test]
fn a_chat_request_gets_one_answer_and_no_probabilities() {
    for good in [
        json!({"n": 1, "logprobs": false, "top_logprobs": null}),
        json!({"n": null, "logprobs": null, "response_format": {"type": "text"}}),
        json!({"response_format": {"type": "text", "json_schema": null}}),
    ] {
        assert!(check_chat(fields(&good)).is_ok(), "{good}");
    }
    for bad in [
        json!({"n": 2}),
        json!({"n": true}),
        json!({"n": 1.0}),
        json!({"logprobs": 0}),
        json!({"logprobs": true}),
        json!({"top_logprobs": 0}),
    ] {
        assert_eq!(
            refused(check_chat(fields(&bad))),
            "n, logprobs and top_logprobs are not currently supported",
            "{bad}"
        );
    }
    for (format, message) in [
        (json!("text"), "response_format must be an object"),
        (json!({}), "unsupported response_format"),
        (
            json!({"type": "json_object"}),
            "response_format json_object is not supported",
        ),
        (
            json!({"type": "json_schema", "json_schema": {}}),
            "response_format json_schema is not supported",
        ),
    ] {
        let body = json!({"response_format": format});
        assert_eq!(refused(check_chat(fields(&body))), message);
    }
}

#[test]
fn a_text_request_gets_one_text_and_nothing_else() {
    let good = json!({"suffix": null, "logprobs": null, "echo": false, "n": 1, "best_of": 1});
    assert!(check_text(fields(&good)).is_ok());
    for (body, message) in [
        (json!({"suffix": "x"}), "suffix is not supported"),
        (json!({"logprobs": 0}), "logprobs is not supported"),
        (json!({"echo": true}), "echo is not supported"),
        (json!({"echo": 0}), "echo is not supported"),
        (json!({"n": 2}), "n must be 1"),
        (json!({"n": true}), "n must be 1"),
        (json!({"best_of": 3}), "best_of must be 1"),
        (
            json!({"thinking_token_budget": 5}),
            "thinking_token_budget is not supported for text completions",
        ),
    ] {
        assert_eq!(refused(check_text(fields(&body))), message, "{body}");
    }
}

fn tool(name: &str) -> Value {
    json!({"type": "function", "function": {"name": name, "parameters": {"type": "object"}}})
}

fn names(body: Value) -> Result<Vec<String>, ApiError> {
    let tools = callable_tools(fields(&body))?;
    Ok(tools.into_iter().map(|tool| tool.name).collect())
}

#[test]
fn offered_tools_can_be_called_unless_the_choice_is_none() {
    let two = json!([tool("a"), tool("b")]);
    for choice in [json!(null), json!("auto")] {
        let body = json!({"tools": two, "tool_choice": choice, "parallel_tool_calls": true});
        assert_eq!(names(body).unwrap(), ["a", "b"]);
    }
    let none = json!({"tools": two, "tool_choice": "none", "parallel_tool_calls": false});
    assert!(names(none).unwrap().is_empty());
    for no_tools in [
        json!({}),
        json!({"tools": null, "tool_choice": "none"}),
        json!({"tools": [], "tool_choice": "auto", "parallel_tool_calls": false}),
    ] {
        assert!(names(no_tools).unwrap().is_empty());
    }
    let bare = json!({"tools": [{"function": {"name": "a", "parameters": null}}]});
    let tools = callable_tools(fields(&bare)).unwrap();
    assert_eq!(tools[0].parameters, json!({}));
}

#[test]
fn a_choice_that_makes_no_sense_or_needs_a_grammar_is_refused() {
    let one = json!([tool("a")]);
    let named = |name: Value| json!({"type": "function", "function": {"name": name}});
    let strict = json!([{"function": {"name": "a", "strict": true}}]);
    for (body, message) in [
        (
            json!({"tool_choice": "required"}),
            "tool_choice requires tools",
        ),
        (
            json!({"tools": [], "tool_choice": "required"}),
            "tool_choice requires at least one tool",
        ),
        (
            json!({"tools": one, "tool_choice": "required"}),
            "tool_choice required is not supported",
        ),
        (
            json!({"tools": one, "tool_choice": named(json!("a"))}),
            "a named tool_choice is not supported",
        ),
        (
            json!({"tools": one, "tool_choice": named(json!("b"))}),
            "invalid named tool_choice",
        ),
        (
            json!({"tools": one, "tool_choice": named(json!([]))}),
            "invalid named tool_choice",
        ),
        (
            json!({"tools": one, "tool_choice": "some"}),
            "invalid tool_choice",
        ),
        (
            json!({"tools": one, "parallel_tool_calls": 1}),
            "parallel_tool_calls must be a boolean",
        ),
        (
            json!({"tools": one, "parallel_tool_calls": false}),
            "parallel_tool_calls false is not supported",
        ),
        (json!({"tools": strict}), "strict tools are not supported"),
    ] {
        assert_eq!(refused(names(body.clone())), message, "{body}");
    }
}
