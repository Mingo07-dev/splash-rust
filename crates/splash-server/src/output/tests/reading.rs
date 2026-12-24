//! What outputs read as (test_tool_call_reading.py).

use serde_json::{Value, json};

use super::*;

fn schemas() -> Vec<Tool> {
    tools(&[
        (
            "roll_cut",
            json!({"type": "object", "properties": {
                "cut_at": {"type": "string"}, "shift": {"type": "number"},
                "new_time": {"type": "string"}, "item": {"type": "string"}}}),
        ),
        (
            "cut_at",
            json!({"type": "object",
                   "properties": {"time": {"type": ["string", "number"]}},
                   "required": ["time"]}),
        ),
        (
            "note",
            json!({"type": "object", "properties": {"text": {"type": "string"}},
                   "additionalProperties": false}),
        ),
    ])
}

/// The content and calls read from `text`, the same however the text arrives.
pub fn read_with(text: &str, tools: &[Tool]) -> (String, Vec<(String, Value)>) {
    let whole = project(text, tools, false, 0);
    for size in [1, 5] {
        assert_eq!(project(text, tools, false, size), whole, "{size} {text:?}");
    }
    let calls = whole
        .objects()
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value))
        .collect();
    for (_, arguments) in &whole.calls {
        let value: Value = serde_json::from_str(arguments).unwrap();
        // Rewriting drops nothing, so each key is written once.
        assert_eq!(&serde_json::to_string(&value).unwrap(), arguments);
    }
    (whole.content, calls)
}

fn read(text: &str) -> (String, Vec<(String, Value)>) {
    read_with(text, &schemas())
}

pub fn calls_of(expected: &[(&str, Value)]) -> Vec<(String, Value)> {
    expected
        .iter()
        .map(|(name, value)| ((*name).to_owned(), value.clone()))
        .collect()
}

#[test]
fn outputs_read_into_calls() {
    let tagged = "<p>\n</parameter>\n</p>\nEND = \"</function>\"\n\
                  OPEN = \"<parameter=\" \"<tool_call>\"\n</parameter>";
    let lines = "\nline 1\n<b>line 2</b>\n";
    let parses = [
        (
            call("roll_cut", &[("item", "s1"), ("shift", "-0.5")]),
            "roll_cut",
            json!({"item": "s1", "shift": -0.5}),
        ),
        (
            call("cut_at", &[("time", "12:00")]),
            "cut_at",
            json!({"time": "12:00"}),
        ),
        (
            "<tool_call>\n<function=roll_cut>\n<parameter=item>\ns1\n</parameter>\n</function>"
                .to_owned(),
            "roll_cut",
            json!({"item": "s1"}),
        ),
        (
            "<tool_call>\n<function=roll_cut>\n<parameter=item>\ns1\n</parameter>\n</tool_call>"
                .to_owned(),
            "roll_cut",
            json!({"item": "s1"}),
        ),
        (
            "<tool_call>\n<function= roll_cut >\n<parameter= item >\ns1\n</parameter>\n\
             </function>\n</tool_call>"
                .to_owned(),
            "roll_cut",
            json!({"item": "s1"}),
        ),
        (
            call("roll_cut", &[("item", "s1"), ("count", "2")]),
            "roll_cut",
            json!({"item": "s1", "count": "2"}),
        ),
        (
            call("note", &[("count", "2")]),
            "note",
            json!({"count": "2"}),
        ),
        (
            call("roll_cut", &[("item", lines)]),
            "roll_cut",
            json!({"item": lines}),
        ),
        (
            call("roll_cut", &[("item", tagged)]),
            "roll_cut",
            json!({"item": tagged}),
        ),
        (
            "<tool_call>\n<function=roll_cut>\n<parameter=item>\ns1\n</parameter>\n".to_owned(),
            "roll_cut",
            json!({"item": "s1"}),
        ),
    ];
    for (text, name, arguments) in parses {
        assert_eq!(
            read(&text),
            (String::new(), calls_of(&[(name, arguments)])),
            "{text:?}"
        );
    }
}

#[test]
fn text_around_a_call_and_an_undeclared_tool() {
    let text = format!("Let me cut it.\n\n{}", call("cut_at", &[("time", "1")]));
    let (content, calls) = read(&text);
    assert_eq!(content.trim(), "Let me cut it.");
    assert_eq!(calls, calls_of(&[("cut_at", json!({"time": 1}))]));
    let text = format!("Sure.</think> Here{}", call("roll_cut", &[]));
    assert_eq!(
        read(&text),
        ("Sure. Here".into(), calls_of(&[("roll_cut", json!({}))]))
    );
    let text = call("search", &[("limit", "5"), ("query", "a b")]);
    let arguments = json!({"limit": "5", "query": "a b"});
    assert_eq!(
        read(&text),
        (String::new(), calls_of(&[("search", arguments)]))
    );
}

#[test]
fn a_call_takes_the_declared_name_in_any_case() {
    let (_, calls) = read(&call("Roll_Cut", &[]));
    assert_eq!(calls[0].0, "roll_cut");
}

#[test]
fn mixed_parameter_types_beside_text() {
    let schema = json!({"type": "object", "properties": {
        "text": {"type": "string"}, "count": {"type": "integer"},
        "flags": {"type": "array", "items": {"type": "boolean"}},
        "maybe": {"type": ["number", "null"]}}, "additionalProperties": false});
    let arguments = [
        ("text", " 3 "),
        ("count", "3"),
        ("flags", "[true,false]"),
        ("maybe", "null"),
    ];
    let text = format!("visible prefix {} visible suffix", call("echo", &arguments));
    let (content, calls) = read_with(&text, &tools(&[("echo", schema)]));
    assert_eq!(content, "visible prefix  visible suffix");
    let expected = json!({"text": " 3 ", "count": 3, "flags": [true, false], "maybe": null});
    assert_eq!(calls, calls_of(&[("echo", expected)]));
}

#[test]
fn closing_tags_stay_inside_a_raw_value() {
    let value = "hello</function>\n</tool_call>world";
    let text = call("echo", &[("x", value)]);
    let (content, calls) = read_with(&text, &tools(&[("echo", json!({}))]));
    assert_eq!(content, "");
    assert_eq!(calls, calls_of(&[("echo", json!({"x": value}))]));
}

#[test]
fn a_call_that_names_no_function_reads_as_its_text() {
    let long = "x".repeat(257);
    for name in ["", "  ", long.as_str()] {
        let nameless = call(name, &[("item", "x")]);
        assert_eq!(read(&nameless), (nameless.clone(), vec![]));
        let both = format!("{nameless}\n{}", call("roll_cut", &[("item", "y")]));
        let (content, calls) = read(&both);
        assert_eq!(content.trim(), nameless);
        assert_eq!(calls, calls_of(&[("roll_cut", json!({"item": "y"}))]));
    }
    for ending in [
        "<tool_call>\n<function= ".to_owned(),
        format!("<tool_call>\n<function={long}"),
    ] {
        assert_eq!(read(&ending), (ending.clone(), vec![]));
    }
}

#[test]
fn calls_open_only_where_the_template_writes_them() {
    for prose in [
        "Fix the </parameter> and <function= handling.\n",
        "Wrap calls in <tool_call> tags with <function=NAME> inside.\n",
        "<tool_call>\n{\"name\": \"roll_cut\", \"arguments\": {}}\n</tool_call>\n",
    ] {
        let text = format!("{prose}{}", call("roll_cut", &[("item", "x")]));
        let calls = calls_of(&[("roll_cut", json!({"item": "x"}))]);
        assert_eq!(read(&text), (prose.to_owned(), calls));
    }
    for text in [
        "The literal marker is <tool_call> and it starts a tool call. END",
        "<tool_call>\n{\"name\": \"note\", \"arguments\": {\"text\": \"a\"}}\n</tool_call>",
        "<function=note>\n<parameter=text>\na\n</parameter>\n</function>",
    ] {
        assert_eq!(read(text), (text.to_owned(), vec![]));
    }
}

#[test]
fn a_repeated_or_nameless_parameter_is_dropped() {
    let repeated = call("roll_cut", &[("item", "a"), ("shift", "1"), ("item", "b")]);
    let expected = json!({"item": "a", "shift": 1});
    assert_eq!(read(&repeated).1, calls_of(&[("roll_cut", expected)]));
    let nameless = call("note", &[("", "a"), ("text", "b")]);
    let expected = json!({"text": "b"});
    assert_eq!(read(&nameless).1, calls_of(&[("note", expected)]));
}

#[test]
fn every_call_and_the_text_between_calls() {
    let four: Vec<String> = (0..4)
        .map(|index| {
            let (item, shift) = (format!("s{index}"), index.to_string());
            call("roll_cut", &[("item", &item), ("shift", &shift)])
        })
        .collect();
    let calls = read(&four.join("\n")).1;
    assert_eq!(calls.len(), 4);
    assert_eq!(calls[3].1, json!({"item": "s3", "shift": 3}));
    let (first, second) = (
        call("note", &[("text", "a")]),
        call("note", &[("text", "b")]),
    );
    assert_eq!(read(&format!("Let me check. {first}")).0, "Let me check. ");
    assert_eq!(
        read(&format!("before{first}between{second}after")).0,
        "beforebetweenafter"
    );
    let open = call("roll_cut", &[]);
    for closed in [open.as_str(), open.trim_end_matches("\n</tool_call>")] {
        assert_eq!(read(&format!("{closed}\nDone.")).0.trim(), "Done.");
    }
    let repeated = format!("{}</function></tool_call>", call("note", &[("text", "p9")]));
    let calls = calls_of(&[("note", json!({"text": "p9"}))]);
    assert_eq!(read(&repeated), ("</function></tool_call>".into(), calls));
}

#[test]
fn a_call_the_token_limit_cuts_is_no_call() {
    let cut = "Deleting.\n<tool_call>\n<function=note>\n<parameter=text>\nrm -rf /";
    let read = project(cut, &schemas(), true, 0);
    assert_eq!(read.content, "Deleting.\n");
    assert!(read.calls.is_empty());
    for (function, name) in [
        ("roll_cut", "cut_at"),
        ("roll_cut", "count"),
        ("note", "count"),
    ] {
        let cut = format!(
            "<tool_call>\n<function={function}>\n<parameter=item>\ns1\n</parameter>\n\
             <parameter={name}>\n12:"
        );
        assert_eq!(project(&cut, &schemas(), true, 0), Read::default());
    }
}
