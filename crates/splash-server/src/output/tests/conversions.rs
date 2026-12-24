//! What a parameter's text converts to, by the types its schema gives it
//! (test_tool_call_reading.py and test_tool_unicode.py).

use serde_json::{Value, json};

use super::reading::{calls_of, read_with};
use super::*;
use crate::output::schema::{JsonType, Types};
use crate::output::values::{MAX_VALUE_DEPTH, convert};

#[test]
fn values_convert_by_their_declared_types() {
    let conversions: Vec<(Value, &str, Value)> = vec![
        (json!({"type": "string"}), "123", json!("123")),
        (json!({"type": "string"}), "true", json!("true")),
        (json!({"type": "integer"}), "42", json!(42)),
        (json!({"type": "integer"}), " 12 ", json!(12)),
        (json!({"type": "integer"}), "1_000", json!("1_000")),
        (json!({"type": "integer"}), "+5", json!("+5")),
        (json!({"type": "integer"}), "012", json!("012")),
        (json!({"type": "integer"}), "4.5", json!(4.5)),
        (json!({"type": "integer"}), "abc", json!("abc")),
        (json!({"type": "number"}), "-0.5", json!(-0.5)),
        (json!({"type": "number"}), "2.0", json!(2.0)),
        (json!({"type": "number"}), "1e3", json!(1000.0)),
        (
            json!({"type": "number"}),
            "12345678901234567890",
            json!(12345678901234567890u64),
        ),
        (json!({"type": "number"}), "inf", json!("inf")),
        (json!({"type": "number"}), "NaN", json!("NaN")),
        (json!({"type": "boolean"}), "true", json!(true)),
        (json!({"type": "boolean"}), "True", json!(true)),
        (json!({"type": "boolean"}), " False ", json!(false)),
        (json!({"type": "boolean"}), "TRUE", json!("TRUE")),
        (json!({"type": ["integer", "null"]}), "None", json!(null)),
        (json!({"type": "integer"}), "True", json!("True")),
        (
            json!({"type": ["string", "boolean"]}),
            "True",
            json!("True"),
        ),
        (json!({"type": ["string", "null"]}), "None", json!("None")),
        (json!({"type": "object"}), r#"{"a": 1}"#, json!({"a": 1})),
        (json!({"type": "object"}), "{", json!("{")),
        (json!({"type": "array"}), "[1, 2]", json!([1, 2])),
        (json!({"type": "array"}), r#""x""#, json!("x")),
        (json!({"type": ["string", "null"]}), "null", json!(null)),
        (json!({"type": ["string", "null"]}), "NULL", json!("NULL")),
        (
            json!({"type": ["string", "null"]}),
            r#""null""#,
            json!("\"null\""),
        ),
        (
            json!({"anyOf": [{"type": "string"}, {"type": "null"}]}),
            "null",
            json!(null),
        ),
        (
            json!({"oneOf": [{"type": "string"}, {"type": "null"}]}),
            "none",
            json!("none"),
        ),
        (
            json!({"type": ["string", "number"]}),
            "12:00",
            json!("12:00"),
        ),
        (json!({"type": ["string", "number"]}), "12", json!(12)),
        (
            json!({"type": ["string", "integer"]}),
            "0800",
            json!("0800"),
        ),
        (json!({"type": ["string", "boolean"]}), "1", json!("1")),
        (json!({"type": ["string", "object"]}), "123", json!("123")),
        (
            json!({"type": ["string", "object"]}),
            r#"{"a": 1}"#,
            json!({"a": 1}),
        ),
        (
            json!({"anyOf": [{"type": "string"}, {"type": "integer"}]}),
            "abc",
            json!("abc"),
        ),
        (
            json!({"anyOf": [{"type": "string"}, {"type": "integer"}]}),
            "7",
            json!(7),
        ),
        (json!({"anyOf": [{"type": "integer"}, {}]}), "x", json!("x")),
        (
            json!({"allOf": [{"type": "integer"}, {"minimum": 0}]}),
            "5",
            json!(5),
        ),
        (json!({"enum": [1, 2, "x"]}), "1", json!(1)),
        (json!({"enum": [1, 2, "x"]}), "x", json!("x")),
        (json!({}), r#"{"a": 1}"#, json!("{\"a\": 1}")),
        (json!({}), "7", json!("7")),
        (json!({}), "seven", json!("seven")),
        (json!({}), "True", json!("True")),
        (json!({"description": "a count"}), "7", json!("7")),
        (json!({"type": "str"}), "42", json!("42")),
        (json!({"type": "text"}), "true", json!("true")),
        (json!({"type": ["string", "int"]}), "12", json!(12)),
        (json!({"type": ["string", "float"]}), "4.5", json!(4.5)),
        (json!({"type": "bool"}), "True", json!(true)),
        (
            json!({"type": ["string", "dict"]}),
            r#"{"a": 1}"#,
            json!({"a": 1}),
        ),
        (json!({"type": ["string", "list"]}), "[1, 2]", json!([1, 2])),
        (json!({"type": "STRING"}), "42", json!("42")),
        (json!({"type": "Integer"}), "7", json!(7)),
        (json!({"type": " Boolean "}), "True", json!(true)),
        (json!({"type": "any"}), "7", json!("7")),
        (json!({"type": "any"}), r#""x""#, json!("\"x\"")),
        (json!({"type": "any"}), "seven", json!("seven")),
        (json!({"type": ["string", "any"]}), "7", json!("7")),
        (json!({"type": ["integer", "any"]}), "7", json!("7")),
        (
            json!({"type": ["null", {"type": "integer"}]}),
            "7",
            json!("7"),
        ),
        (
            json!({"type": "integer", "allOf": [{"type": "any"}]}),
            "7",
            json!(7),
        ),
        (
            json!({"type": "any", "allOf": [{"type": "integer"}]}),
            "7",
            json!(7),
        ),
    ];
    for (schema, text, value) in conversions {
        let tool = json!({"type": "object", "properties": {"value": schema}});
        let (_, calls) = read_with(&call("f", &[("value", text)]), &tools(&[("f", tool)]));
        assert_eq!(
            calls,
            calls_of(&[("f", json!({"value": value}))]),
            "{schema} {text:?}"
        );
    }
}

/// The values the arguments of one call of `f` with these parameters read as.
fn converted(schema: Value, arguments: &[(&str, &str)]) -> Value {
    let (_, mut calls) = read_with(&call("f", arguments), &tools(&[("f", schema)]));
    assert_eq!(calls.len(), 1);
    calls.remove(0).1
}

#[test]
fn arguments_are_always_strict_json() {
    let nested = format!("{}0{}", "[".repeat(10000), "]".repeat(10000));
    let huge = "9".repeat(5000);
    let long = "9".repeat(30);
    let schema = json!({"properties": {
        "constant": {"type": "number"}, "overflow": {"type": "number"},
        "integer": {"type": "integer"}, "long": {"type": "integer"},
        "nested": {"type": "array"}}});
    let arguments = [
        ("constant", "NaN"),
        ("overflow", "1e10000"),
        ("integer", huge.as_str()),
        ("long", long.as_str()),
        ("nested", nested.as_str()),
    ];
    let value = converted(schema, &arguments);
    for (name, text) in arguments {
        assert_eq!(value[name], json!(text), "{name}");
    }
}

#[test]
fn values_have_a_nesting_limit() {
    let array = |depth: usize| format!("{}0{}", "[".repeat(depth), "]".repeat(depth));
    let arrays = Types::of([JsonType::Array]);
    assert!(convert(&array(MAX_VALUE_DEPTH), arrays).is_array());
    let deep = array(MAX_VALUE_DEPTH + 1);
    assert_eq!(convert(&deep, arrays), json!(deep));
    let object = format!(
        "{}0{}",
        "{\"value\":".repeat(MAX_VALUE_DEPTH + 1),
        "}".repeat(MAX_VALUE_DEPTH + 1)
    );
    assert_eq!(
        convert(&object, Types::of([JsonType::Object])),
        json!(object)
    );
    let escaped = r#"brackets in a string: \"[{]}\""#.repeat(MAX_VALUE_DEPTH + 1);
    let written = serde_json::to_string(&escaped).unwrap();
    assert_eq!(
        convert(&written, Types::of([JsonType::Integer])),
        json!(escaped)
    );
}

#[test]
fn typed_strings_keep_their_text_and_edges() {
    let schema = json!({"type": "object", "properties": {
        "text": {"type": "string"}, "count": {"type": "integer"}}});
    assert_eq!(
        converted(schema.clone(), &[("text", "123"), ("count", "3")]),
        json!({"text": "123", "count": 3})
    );
    assert_eq!(
        converted(schema, &[("text", " \"line\"\n")]),
        json!({"text": " \"line\"\n"})
    );
    let listed = json!({"type": "object", "properties": {
        "text": {"type": "string", "enum": [" edge "]}}});
    assert_eq!(
        converted(listed, &[("text", " edge ")]),
        json!({"text": " edge "})
    );
}

#[test]
fn constants_and_local_references_give_types() {
    let constants = json!({"type": "object",
        "properties": {"n": {"const": 5}, "on": {"const": true}}});
    assert_eq!(
        converted(constants, &[("n", "5"), ("on", "true")]),
        json!({"n": 5, "on": true})
    );
    let point = json!({"type": "object",
        "properties": {"point": {"$ref": "#/$defs/Point"}},
        "$defs": {"Point": {"type": "object"}}});
    assert_eq!(
        converted(point, &[("point", "{\"x\": 1}")]),
        json!({"point": {"x": 1}})
    );
    let node = json!({"$defs": {"Node": {"type": "object", "properties": {
        "name": {"type": "string"}, "size": {"type": "integer"},
        "children": {"type": "array", "items": {"$ref": "#/$defs/Node"}}}}},
        "$ref": "#/$defs/Node"});
    let arguments = [("name", "root"), ("size", "3"), ("children", "[]")];
    assert_eq!(
        converted(node, &arguments),
        json!({"name": "root", "size": 3, "children": []})
    );
}

#[test]
fn any_schema_gives_types() {
    let city = |schema: Value| converted(schema, &[("city", "3")])["city"].clone();
    let integer = json!({"city": {"type": "integer"}});
    assert_eq!(
        city(json!({"type": "dict", "properties": integer})),
        json!(3)
    );
    assert_eq!(city(json!({"allOf": [{"properties": integer}]})), json!(3));
    let remote = json!({"properties": {"city":
        {"$ref": "https://example.test/x", "type": "integer"}}});
    assert_eq!(city(remote), json!(3));
    // A schema nested too deep, or with a cycle of references, gives no types.
    let mut deep = json!({"type": "integer"});
    for _ in 0..80 {
        deep = json!({"items": deep});
    }
    assert_eq!(
        city(json!({"properties": {"city": {"type": "integer"}, "x": deep}})),
        json!("3")
    );
    let cycle = json!({"$ref": "#/$defs/a", "properties": integer,
        "$defs": {"a": {"$ref": "#/$defs/a"}}});
    assert_eq!(city(cycle), json!("3"));
}

#[test]
fn a_long_chain_of_references_gives_no_types() {
    let mut definitions = serde_json::Map::new();
    for index in 0..5000 {
        let next = format!("#/$defs/{}", index + 1);
        definitions.insert(index.to_string(), json!({"$ref": next}));
    }
    definitions.insert("5000".into(), json!({"type": "integer"}));
    let schema = json!({"properties": {"city": {"$ref": "#/$defs/0"}},
                        "$defs": definitions});
    assert_eq!(converted(schema, &[("city", "3")]), json!({"city": "3"}));
}

#[test]
fn values_that_spell_no_json_of_their_type_stay_text() {
    let schema = json!({"type": "object", "properties": {
        "values": {"type": "array", "items": {"type": "number"}},
        "ids": {"type": "array"}, "label": {"type": "string"},
        "flag": {"type": "boolean"},
        "place": {"anyOf": [{"type": "string"}, {"type": "object"}]}}});
    for (name, text, expected) in [
        ("values", "[1.5, NaN, 3.0]", json!("[1.5, NaN, 3.0]")),
        ("ids", "{1, 2, 3}", json!("{1, 2, 3}")),
        ("label", "null", json!("null")),
        ("flag", "yes", json!("yes")),
        ("flag", "True", json!(true)),
        ("place", "{\"city\": \"Paris\"}", json!({"city": "Paris"})),
        ("place", "Paris", json!("Paris")),
    ] {
        assert_eq!(
            converted(schema.clone(), &[(name, text)]),
            json!({name: expected})
        );
    }
}

fn echo(schema: Value) -> Vec<Tool> {
    tools(&[(
        "echo",
        json!({"type": "object", "properties": {"value": schema}}),
    )])
}

#[test]
fn json_with_lone_surrogates_keeps_its_text() {
    for kind in ["object", "array", "integer"] {
        for raw in [
            r#""\ud800""#,
            r#""\udfff\ud800""#,
            r#"{"nested":[{"\ud800":"x"}]}"#,
            r#"["\udfff"]"#,
        ] {
            let text = call("echo", &[("value", raw)]);
            let (_, calls) = read_with(&text, &echo(json!({"type": kind})));
            assert_eq!(calls[0].1, json!({"value": raw}), "{kind}");
        }
    }
}

#[test]
fn unicode_values_stream_as_compact_json_at_any_split() {
    let object = serde_json::to_string(&json!({"🌍": ["中文", "\\ud800"]})).unwrap();
    for (schema, raw, expected) in [
        (json!({}), r#""🌍""#, json!("\"🌍\"")),
        (json!({"type": "integer"}), r#""🌍""#, json!("🌍")),
        (
            json!({"type": "object"}),
            object.as_str(),
            json!({"🌍": ["中文", "\\ud800"]}),
        ),
        (json!({"type": "string"}), r"\ud800", json!("\\ud800")),
        (json!({"type": "string"}), "中文🌍", json!("中文🌍")),
    ] {
        let text = call("echo", &[("value", raw)]);
        let canonical = serde_json::to_string(&json!({"value": expected})).unwrap();
        for size in 1..=text.chars().count() {
            let read = project(&text, &echo(schema.clone()), false, size);
            assert_eq!(read.calls[0].1, canonical, "{raw} {size}");
        }
    }
}

#[test]
fn line_separators_are_escaped() {
    let text = call("echo", &[("value", "a\u{2028}b\u{85}\u{2029}")]);
    let read = project(&text, &echo(json!({})), false, 1);
    assert_eq!(read.calls[0].1, r#"{"value":"a\u2028b\u0085\u2029"}"#);
}

#[test]
fn parameter_names_lose_surrounding_space() {
    for (written, name) in [("shift ", "shift"), (" a b\t", "a b"), ("名前", "名前")] {
        let read = project(&call("echo", &[(written, "x")]), &echo(json!({})), false, 0);
        assert_eq!(read.objects()[0].1, json!({name: "x"}));
    }
}
