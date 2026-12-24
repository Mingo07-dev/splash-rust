//! What a request asks of the template besides the messages.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/chat_templates.py and server/tool_schema.py (Apache-2.0; see
//! NOTICE). Changes: the Qwen family's effort names only; a tool's name may be in
//! any Unicode form.

use std::collections::HashSet;

use serde_json::{Map, Value, json};
use splash_tokenizer::RenderOptions;

use crate::error::ApiError;
use crate::fields::{flag, given};

/// Names the renderer sets itself.
const RESERVED_KWARGS: [&str; 9] = [
    "add_generation_prompt",
    "chat_template",
    "continue_final_message",
    "conversation",
    "documents",
    "messages",
    "return_dict",
    "tokenize",
    "tools",
];

pub(super) fn render_options(body: &Map<String, Value>) -> Result<RenderOptions, ApiError> {
    Ok(RenderOptions {
        add_generation_prompt: flag(body, "add_generation_prompt")?.unwrap_or(true),
        tools: tools(body)?,
        kwargs: kwargs(body)?,
    })
}

fn tools(body: &Map<String, Value>) -> Result<Option<Value>, ApiError> {
    let Some(tools) = given(body, "tools") else {
        return Ok(None);
    };
    let tools = tools
        .as_array()
        .ok_or_else(|| ApiError::invalid("tools must be an array"))?;
    let mut names = HashSet::new();
    let tools = tools
        .iter()
        .map(|tool| {
            let kind = &tool["type"];
            if !tool.is_object() || !(kind.is_null() || kind == "function") {
                return Err(ApiError::invalid("only function tools are supported"));
            }
            let function = &tool["function"];
            if !function.is_object() {
                return Err(ApiError::invalid("a function tool needs a function object"));
            }
            let name = function["name"]
                .as_str()
                .filter(|name| is_tag_name(name))
                .ok_or_else(|| {
                    ApiError::invalid(
                        "tool name must be 1 to 256 characters without <, >, line breaks or \
                         surrounding whitespace",
                    )
                })?;
            if !names.insert(name) {
                return Err(ApiError::invalid(format!("duplicate tool name: {name}")));
            }
            let schema = &function["parameters"];
            if !(schema.is_null() || schema.is_object() || schema.is_boolean()) {
                return Err(ApiError::invalid(format!("invalid tool schema for {name}")));
            }
            if !(function["strict"].is_null() || function["strict"].is_boolean()) {
                return Err(ApiError::invalid(format!(
                    "strict must be a boolean for tool {name}"
                )));
            }
            Ok(typed(tool))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Some(Value::Array(tools)))
}

/// Whether the model can write `name` in a call's opening tag.
fn is_tag_name(name: &str) -> bool {
    let blank = [' ', '\t', '\n', '\r'];
    (1..=256).contains(&name.chars().count())
        && !name.contains(['<', '>', '\n', '\r'])
        && !name.starts_with(blank)
        && !name.ends_with(blank)
}

/// `tool` with its type, which comes first where it was left out.
fn typed(tool: &Value) -> Value {
    if tool["type"] == "function" {
        return tool.clone();
    }
    let mut with_type = Map::from_iter([("type".to_owned(), json!("function"))]);
    for (key, value) in tool.as_object().into_iter().flatten() {
        if key != "type" {
            with_type.insert(key.clone(), value.clone());
        }
    }
    Value::Object(with_type)
}

/// The template's own variables: `chat_template_kwargs` and the request's
/// thinking and effort, under the names the template knows.
fn kwargs(body: &Map<String, Value>) -> Result<Map<String, Value>, ApiError> {
    let mut kwargs = match given(body, "chat_template_kwargs") {
        None => Map::new(),
        Some(Value::Object(kwargs)) => kwargs.clone(),
        Some(_) => return Err(ApiError::invalid("chat_template_kwargs must be an object")),
    };
    if let Some(name) = RESERVED_KWARGS
        .iter()
        .find(|name| kwargs.contains_key(**name))
    {
        return Err(ApiError::invalid(format!(
            "chat_template_kwargs cannot set {name}"
        )));
    }
    let thinking = thinking(body, &kwargs)?;
    let thinking = apply_effort(body, &mut kwargs, thinking)?;
    if let Some(thinking) = thinking {
        kwargs.insert("enable_thinking".to_owned(), thinking.into());
    }
    if let Some(preserve) = flag(body, "preserve_thinking")? {
        kwargs.insert("preserve_thinking".to_owned(), preserve.into());
    }
    Ok(kwargs)
}

/// `enable_thinking` from the request or its kwargs, which must agree.
fn thinking(
    body: &Map<String, Value>,
    kwargs: &Map<String, Value>,
) -> Result<Option<bool>, ApiError> {
    let top = flag(body, "enable_thinking")?;
    let inner = flag(kwargs, "enable_thinking")?;
    match (top, inner) {
        (Some(top), Some(inner)) if top != inner => Err(ApiError::invalid(
            "enable_thinking and chat_template_kwargs enable_thinking differ",
        )),
        _ => Ok(top.or(inner)),
    }
}

/// Puts the effort in `kwargs` and gives whether to think after it.
fn apply_effort(
    body: &Map<String, Value>,
    kwargs: &mut Map<String, Value>,
    mut thinking: Option<bool>,
) -> Result<Option<bool>, ApiError> {
    if let Some(effort) = given(body, "reasoning_effort") {
        let effort = effort
            .as_str()
            .and_then(effort_name)
            .ok_or_else(|| ApiError::invalid("invalid reasoning_effort"))?;
        match effort {
            "none" => thinking = Some(false),
            _ if thinking != Some(false) => {
                thinking = Some(true);
                kwargs.insert("reasoning_effort".to_owned(), effort.into());
            }
            _ => {}
        }
    }
    // Given to the template itself, a name it does not know stays.
    let inner = kwargs.get("reasoning_effort").and_then(Value::as_str);
    if let Some(effort) = inner.and_then(effort_name) {
        if effort == "none" && thinking == Some(false) {
            kwargs.shift_remove("reasoning_effort");
        } else {
            kwargs.insert("reasoning_effort".to_owned(), effort.into());
        }
    }
    Ok(thinking)
}

/// The template's name for an effort a client may ask for.
fn effort_name(effort: &str) -> Option<&'static str> {
    match effort {
        "none" | "off" => Some("none"),
        "minimal" | "low" => Some("low"),
        "medium" | "high" => Some("high"),
        "xhigh" | "max" => Some("xhigh"),
        _ => None,
    }
}
