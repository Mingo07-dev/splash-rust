//! What a request asks of the template besides the messages.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/chat_templates.py and server/tool_schema.py, and 1.9.1-m1.1
//! (353ce8f3), server/frontend.py (Apache-2.0; see NOTICE). Changes: each
//! family's effort names are given, not probed; a tool's name may be in any
//! Unicode form.

use std::collections::HashSet;

use serde_json::{Map, Value, json};
use splash_tokenizer::RenderOptions;

use super::ChatFormat;
use crate::error::ApiError;
use crate::fields::{flag, given};

const EFFORT: &str = "reasoning_effort";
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

/// What a request asks of its prompt.
pub(super) struct Asked {
    pub template: RenderOptions,
    /// The request wants no reasoning and the template cannot tell the model.
    pub reasoning_off: bool,
}

pub(super) fn read(format: ChatFormat, body: &Map<String, Value>) -> Result<Asked, ApiError> {
    let add_generation_prompt = flag(body, "add_generation_prompt")?.unwrap_or(true);
    let tools = tools(format, body)?;
    let (kwargs, reasoning_off) = kwargs(format, body)?;
    Ok(Asked {
        template: RenderOptions {
            add_generation_prompt,
            tools,
            kwargs,
        },
        reasoning_off,
    })
}

fn tools(format: ChatFormat, body: &Map<String, Value>) -> Result<Option<Value>, ApiError> {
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
            if format.recipients().contains(&name) {
                return Err(ApiError::invalid(format!(
                    "tool {name} cannot be called by this model: a message that opens as its \
                     call is the model's own reasoning or text"
                )));
            }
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
/// thinking and effort, under the names the template knows. With them, whether
/// the reasoning is off though they do not say so.
fn kwargs(
    format: ChatFormat,
    body: &Map<String, Value>,
) -> Result<(Map<String, Value>, bool), ApiError> {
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
    let effort = asked_effort(format, body)?;
    let (thinking, reasoning_off) = match format {
        ChatFormat::Qwen4 => (apply_effort(effort, &mut kwargs, thinking), false),
        ChatFormat::Glimmer | ChatFormat::NemoChonk => (
            thinking,
            apply_strength(format, effort, &mut kwargs, thinking),
        ),
    };
    if let Some(thinking) = thinking {
        kwargs.insert("enable_thinking".to_owned(), thinking.into());
    }
    if let Some(preserve) = flag(body, "preserve_thinking")? {
        kwargs.insert("preserve_thinking".to_owned(), preserve.into());
    }
    Ok((kwargs, reasoning_off))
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

/// The template's name for the request's own effort.
fn asked_effort(
    format: ChatFormat,
    body: &Map<String, Value>,
) -> Result<Option<&'static str>, ApiError> {
    given(body, EFFORT)
        .map(|effort| {
            named_effort(format, effort)
                .ok_or_else(|| ApiError::invalid("invalid reasoning_effort"))
        })
        .transpose()
}

fn named_effort(format: ChatFormat, effort: &Value) -> Option<&'static str> {
    effort
        .as_str()
        .and_then(|effort| format.effort_name(effort))
}

/// Puts Qwen4's effort in `kwargs` and gives whether to think after it.
fn apply_effort(
    asked: Option<&'static str>,
    kwargs: &mut Map<String, Value>,
    mut thinking: Option<bool>,
) -> Option<bool> {
    match asked {
        Some("none") => thinking = Some(false),
        Some(effort) if thinking != Some(false) => {
            thinking = Some(true);
            kwargs.insert(EFFORT.to_owned(), effort.into());
        }
        _ => {}
    }
    // Given to the template itself, a name it does not know stays.
    let inner = kwargs.get(EFFORT);
    if let Some(effort) = inner.and_then(|inner| named_effort(ChatFormat::Qwen4, inner)) {
        if effort == "none" && thinking == Some(false) {
            kwargs.shift_remove(EFFORT);
        } else {
            kwargs.insert(EFFORT.to_owned(), effort.into());
        }
    }
    thinking
}

/// Puts Muse Glimmer's or NemoChonk's effort in `kwargs` and gives whether its reasoning is
/// off: then the least effort stands for none. `enable_thinking` outranks the
/// request's effort, and the template's own variable is rendered before it.
fn apply_strength(
    format: ChatFormat,
    asked: Option<&'static str>,
    kwargs: &mut Map<String, Value>,
    thinking: Option<bool>,
) -> bool {
    let off = thinking.map_or(asked == Some("none"), |thinking| !thinking);
    let own = given(kwargs, EFFORT);
    let named = own.and_then(|own| named_effort(format, own));
    if own.is_some() && named.is_none() {
        // The template refuses it by its name.
        return off;
    }
    let off = off || named == Some("none");
    let effort = named.or(asked.filter(|_| !off));
    let effort = effort.filter(|&effort| effort != "none");
    if let Some(effort) = effort.or(off.then_some("low")) {
        kwargs.insert(EFFORT.to_owned(), effort.into());
    }
    off
}
