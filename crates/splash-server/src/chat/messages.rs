//! The messages of a request, in the one shape the template is given.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/chat_messages.py (Apache-2.0; see NOTICE). Changes: OpenAI's chat
//! dialect only, no images, no tool declarations inside system messages.

use std::io;

use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::error::ApiError;

const INCOMPLETE_CALL: &str = "Incomplete tool call:\n";

/// Checks `messages` and gives them with text contents only, leading
/// instructions joined into one system message.
pub(super) fn normalize(messages: Option<&Value>) -> Result<Vec<Value>, ApiError> {
    let messages = messages
        .and_then(Value::as_array)
        .filter(|messages| !messages.is_empty())
        .ok_or_else(|| ApiError::invalid("messages must be a non-empty array"))?;
    let mut instructions = Vec::new();
    let mut turns = Vec::new();
    for message in messages {
        let message = message
            .as_object()
            .ok_or_else(|| ApiError::invalid("each message must be an object"))?;
        let role = role_of(message)?;
        let content = text_of(role, message.get("content"))?;
        if matches!(role, "system" | "developer") && turns.is_empty() {
            instructions.push(content);
        } else {
            append_turn(&mut turns, role, content, message)?;
        }
    }
    if !turns.iter().any(|turn| turn["role"] == "user") {
        return Err(ApiError::invalid("messages must include a user message"));
    }
    if !instructions.is_empty() {
        instructions.retain(|text| !text.is_empty());
        let system = json!({"role": "system", "content": instructions.join("\n\n")});
        turns.insert(0, system);
    }
    Ok(turns)
}

/// Refuses a tool's result that does not say which call it answers: a template
/// that names the result by its call could only say that it failed.
pub(super) fn check_results(messages: Option<&Value>) -> Result<(), ApiError> {
    let nameless = |message: &Value| {
        message["role"] == "tool" && message["tool_call_id"].as_str().is_none_or(str::is_empty)
    };
    let messages = messages.and_then(Value::as_array);
    match messages.and_then(|messages| messages.iter().position(nameless)) {
        None => Ok(()),
        Some(index) => Err(ApiError::invalid(format!(
            "messages[{index}] is a tool message without a tool_call_id: this model's chat \
             template names a tool's result by the call it answers"
        ))),
    }
}

fn role_of(message: &Map<String, Value>) -> Result<&str, ApiError> {
    let role = message.get("role").unwrap_or(&Value::Null);
    match role.as_str() {
        Some(role @ ("system" | "developer" | "user" | "assistant" | "tool")) => Ok(role),
        Some(role) => Err(unsupported_role(role)),
        None => Err(unsupported_role(&role.to_string())),
    }
}

fn unsupported_role(role: &str) -> ApiError {
    ApiError::invalid(format!("unsupported message role: {role}"))
}

/// A content given as a string, as null or as text parts, as one string.
fn text_of(role: &str, content: Option<&Value>) -> Result<String, ApiError> {
    let text_only = || ApiError::invalid("only text message content is supported");
    match content {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => parts.iter().map(|part| part_text(role, part)).collect(),
        Some(_) => Err(text_only()),
    }
}

fn part_text<'a>(role: &str, part: &'a Value) -> Result<&'a str, ApiError> {
    let kind = part["type"].as_str().unwrap_or_default();
    let field = match kind {
        "text" | "input_text" | "output_text" => "text",
        "refusal" => "refusal",
        _ => "",
    };
    if let Some(text) = part[field].as_str() {
        return Ok(text);
    }
    Err(ApiError::invalid(match (role, kind) {
        ("user" | "tool", "image_url" | "input_image") => {
            "image input is not supported: this model is serving without vision"
        }
        ("user" | "tool", _) => "unsupported message content part",
        _ => "only text message content is supported",
    }))
}

/// Appends one message past the leading instructions. An assistant's call whose
/// arguments are text and no object stays text, so that it does not read as a
/// complete call.
fn append_turn(
    turns: &mut Vec<Value>,
    role: &str,
    content: String,
    message: &Map<String, Value>,
) -> Result<(), ApiError> {
    let role = if role == "developer" { "system" } else { role };
    let mut turn = json!({"role": role, "content": content});
    let mut calls = Vec::new();
    if role == "assistant" {
        let reasoning = message.get("reasoning_content").filter(|r| !r.is_null());
        let reasoning = reasoning.or_else(|| message.get("reasoning").filter(|r| r.is_string()));
        if let Some(reasoning) = reasoning {
            turn["reasoning_content"] = reasoning.clone();
        }
        calls = tool_calls(message.get("tool_calls"))?;
    } else if role == "tool"
        && let Some(id) = message.get("tool_call_id").filter(|id| !id.is_null())
    {
        if !id.is_string() {
            return Err(ApiError::invalid("tool_call_id must be a string"));
        }
        turn["tool_call_id"] = id.clone();
    }
    append_with_calls(turns, turn, calls);
    Ok(())
}

fn append_with_calls(turns: &mut Vec<Value>, turn: Value, calls: Vec<Value>) {
    if !calls.iter().any(is_text_call) {
        let mut turn = turn;
        if !calls.is_empty() {
            turn["tool_calls"] = Value::Array(calls);
        }
        turns.push(turn);
        return;
    }
    let mut current = turn;
    for call in calls {
        if !is_text_call(&call) {
            match current["tool_calls"].as_array_mut() {
                Some(kept) => kept.push(call),
                None => current["tool_calls"] = json!([call]),
            }
            continue;
        }
        if says_something(&current) {
            turns.push(current);
        }
        let written = format!("{INCOMPLETE_CALL}{}", spaced_json(&call["function"]));
        turns.push(json!({"role": "assistant", "content": written}));
        current = json!({"role": "assistant", "content": ""});
    }
    if says_something(&current) {
        turns.push(current);
    }
}

fn is_text_call(call: &Value) -> bool {
    call["function"]["arguments"].is_string()
}

fn says_something(turn: &Value) -> bool {
    ["content", "reasoning_content", "tool_calls"]
        .iter()
        .any(|&key| match &turn[key] {
            Value::Null => false,
            Value::String(text) => !text.is_empty(),
            _ => true,
        })
}

fn tool_calls(calls: Option<&Value>) -> Result<Vec<Value>, ApiError> {
    let invalid = || ApiError::invalid("invalid assistant tool call");
    let calls = match calls {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(calls) => calls.as_array().ok_or_else(invalid)?,
    };
    calls
        .iter()
        .map(|call| {
            let function = call["function"].as_object().ok_or_else(invalid)?;
            let name = function.get("name").filter(|name| name.is_string());
            let arguments = call_arguments(function.get("arguments"));
            let mut kept = json!({
                "type": "function",
                "function": {"name": name.ok_or_else(invalid)?, "arguments": arguments},
            });
            match &call["id"] {
                Value::Null => {}
                id @ Value::String(_) => kept["id"] = id.clone(),
                _ => return Err(ApiError::invalid("tool call id must be a string")),
            }
            Ok(kept)
        })
        .collect()
}

/// The arguments as an object, or as the text they came in.
fn call_arguments(arguments: Option<&Value>) -> Value {
    match arguments {
        None | Some(Value::Null) => json!({}),
        Some(Value::String(text)) if text.is_empty() => json!({}),
        Some(Value::String(text)) => serde_json::from_str::<Map<String, Value>>(text)
            .map_or_else(|_| Value::String(text.clone()), Value::Object),
        Some(object @ Value::Object(_)) => object.clone(),
        Some(other) => Value::String(spaced_json(other)),
    }
}

/// JSON with a space after each comma and colon, as upstream writes it.
fn spaced_json(value: &Value) -> String {
    struct Spaced;

    impl serde_json::ser::Formatter for Spaced {
        fn begin_array_value<W: ?Sized + io::Write>(
            &mut self,
            writer: &mut W,
            first: bool,
        ) -> io::Result<()> {
            writer.write_all(if first { b"" } else { b", " })
        }

        fn begin_object_key<W: ?Sized + io::Write>(
            &mut self,
            writer: &mut W,
            first: bool,
        ) -> io::Result<()> {
            writer.write_all(if first { b"" } else { b", " })
        }

        fn begin_object_value<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
            writer.write_all(b": ")
        }
    }

    let mut out = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, Spaced);
    value
        .serialize(&mut serializer)
        .expect("a JSON value serializes into memory");
    String::from_utf8(out).expect("JSON is UTF-8")
}
