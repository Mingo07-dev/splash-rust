//! A parameter's text read as the JSON value its types allow.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/output.py (Apache-2.0; see NOTICE).

use serde_json::Value;

use super::schema::{JsonType, Types};

/// The deepest a value may nest, so that the arguments that hold it can
/// still be read.
pub const MAX_VALUE_DEPTH: usize = 122;

/// `text` as a value of one of `types`; as a string if it spells none.
pub fn convert(text: &str, types: Types) -> Value {
    let string = types.contains(JsonType::String);
    match parse(text) {
        Some(value) if !string => value,
        Some(value) => {
            let kind = JsonType::of(&value);
            let admitted = types.contains(kind)
                || (kind == JsonType::Integer && types.contains(JsonType::Number));
            if admitted && kind != JsonType::String {
                value
            } else {
                Value::from(text)
            }
        }
        // The literals of Python, which the model also writes.
        None => {
            let literal = match text.trim() {
                "True" => Some(Value::Bool(true)),
                "False" => Some(Value::Bool(false)),
                "None" => Some(Value::Null),
                _ => None,
            };
            literal
                .filter(|value| !string && types.contains(JsonType::of(value)))
                .unwrap_or_else(|| Value::from(text))
        }
    }
}

/// `value` as compact JSON, with the line separators some clients split
/// events at escaped.
pub fn dumps(value: &Value) -> String {
    value
        .to_string()
        .replace('\u{85}', "\\u0085")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029")
}

/// Strict JSON that can be written again as it was read.
fn parse(text: &str) -> Option<Value> {
    fits(text).then(|| serde_json::from_str(text).ok())?
}

/// Whether `text` nests no deeper than allowed and holds no integer that
/// would be read as a float, losing digits.
fn fits(text: &str) -> bool {
    let mut depth = 0usize;
    let mut rest = text;
    while let Some(at) = rest.find(['"', '[', '{', ']', '}', '-', '0', '1']) {
        rest = &rest[at..];
        let mut length = 1;
        match rest.as_bytes()[0] {
            b'"' => length = string_length(rest),
            b'[' | b'{' => depth += 1,
            b']' | b'}' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if depth > MAX_VALUE_DEPTH {
            return false;
        }
        rest = &rest[length..];
    }
    integers_fit(text)
}

/// The length of the string that starts `text`, quotes included.
fn string_length(text: &str) -> usize {
    let mut escaped = false;
    for (at, byte) in text.bytes().enumerate().skip(1) {
        match byte {
            _ if escaped => escaped = false,
            b'\\' => escaped = true,
            b'"' => return at + 1,
            _ => {}
        }
    }
    text.len()
}

fn integers_fit(text: &str) -> bool {
    let mut rest = text;
    while let Some(at) = rest.find(|c: char| c == '"' || c == '-' || c.is_ascii_digit()) {
        rest = &rest[at..];
        let length = if rest.starts_with('"') {
            string_length(rest)
        } else {
            let end = rest.find(|c: char| !"-+.eE0123456789".contains(c));
            let number = &rest[..end.unwrap_or(rest.len())];
            let integer = !number.contains(['.', 'e', 'E']);
            if integer && number.parse::<i64>().is_err() && number.parse::<u64>().is_err() {
                return false;
            }
            number.len()
        };
        rest = &rest[length..];
    }
    true
}
