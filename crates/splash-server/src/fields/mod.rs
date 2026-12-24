//! What a generation request's fields ask for, checked. A null field is as
//! good as an absent one, and an unknown one is ignored.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/frontend.py, request_fields.py and dialects/openai.py (Apache-2.0;
//! see NOTICE). Changes: OpenAI's names only; a field this engine has no use
//! for is refused when it is set to something that would change the answer.

mod sampling;
mod tools;

use serde_json::{Map, Value};

use crate::error::ApiError;
pub(crate) use sampling::{Generation, generation};
pub(crate) use tools::callable_tools;

/// The tokens of a text completion that does not say how many.
const TEXT_TOKENS: u32 = 16;

/// The value of `name`, where null is as good as absent.
pub(crate) fn given<'a>(body: &'a Map<String, Value>, name: &str) -> Option<&'a Value> {
    body.get(name).filter(|value| !value.is_null())
}

pub(crate) fn flag(body: &Map<String, Value>, name: &str) -> Result<Option<bool>, ApiError> {
    given(body, name)
        .map(|value| {
            value
                .as_bool()
                .ok_or_else(|| ApiError::invalid(format!("{name} must be a boolean")))
        })
        .transpose()
}

/// How an answer is sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Delivery {
    /// In pieces, as they are generated.
    pub stream: bool,
    /// The token counts follow the last piece.
    pub include_usage: bool,
}

pub(crate) fn delivery(body: &Map<String, Value>) -> Result<Delivery, ApiError> {
    let stream = flag(body, "stream")?.unwrap_or(false);
    if flag(body, "return_progress")? == Some(true) {
        return Err(ApiError::invalid("return_progress is not supported"));
    }
    let invalid = || ApiError::invalid("invalid streaming options");
    let include_usage = match given(body, "stream_options") {
        None => None,
        Some(Value::Object(options)) => flag(options, "include_usage").map_err(|_| invalid())?,
        Some(_) => return Err(invalid()),
    };
    Ok(Delivery {
        stream,
        include_usage: include_usage.unwrap_or(false),
    })
}

/// Refuses a chat request for what no answer here holds.
pub(crate) fn check_chat(body: &Map<String, Value>) -> Result<(), ApiError> {
    let one = given(body, "n").is_none_or(|n| n.as_u64() == Some(1));
    let no_logprobs = given(body, "logprobs").is_none_or(|flag| flag == false);
    if !one || !no_logprobs || given(body, "top_logprobs").is_some() {
        return Err(ApiError::invalid(
            "n, logprobs and top_logprobs are not currently supported",
        ));
    }
    let Some(format) = given(body, "response_format") else {
        return Ok(());
    };
    if !format.is_object() {
        return Err(ApiError::invalid("response_format must be an object"));
    }
    match format["type"].as_str() {
        Some("text") => Ok(()),
        // Either needs a grammar to hold the model to it.
        Some(kind @ ("json_object" | "json_schema")) => Err(ApiError::invalid(format!(
            "response_format {kind} is not supported"
        ))),
        _ => Err(ApiError::invalid("unsupported response_format")),
    }
}

/// Refuses a text completion for more than one text and nothing else.
pub(crate) fn check_text(body: &Map<String, Value>) -> Result<(), ApiError> {
    for name in ["suffix", "logprobs"] {
        if given(body, name).is_some() {
            return Err(ApiError::invalid(format!("{name} is not supported")));
        }
    }
    if given(body, "echo").is_some_and(|echo| echo != false) {
        return Err(ApiError::invalid("echo is not supported"));
    }
    for name in ["best_of", "n"] {
        if given(body, name).is_some_and(|count| count.as_u64() != Some(1)) {
            return Err(ApiError::invalid(format!("{name} must be 1")));
        }
    }
    if given(body, "thinking_token_budget").is_some_and(|budget| budget.as_i64() != Some(-1)) {
        return Err(ApiError::invalid(
            "thinking_token_budget is not supported for text completions",
        ));
    }
    Ok(())
}

/// The most tokens a chat answer may take: what the request says, within the
/// context its prompt leaves, or all of that.
pub(crate) fn chat_budget(
    body: &Map<String, Value>,
    prompt: usize,
    context: u32,
) -> Result<u32, ApiError> {
    let newer = "max_completion_tokens";
    let name = if given(body, newer).is_some() {
        newer
    } else {
        "max_tokens"
    };
    budget(body, name, u32::MAX, prompt, context)
}

/// The most tokens a text completion may take.
pub(crate) fn text_budget(
    body: &Map<String, Value>,
    prompt: usize,
    context: u32,
) -> Result<u32, ApiError> {
    budget(body, "max_tokens", TEXT_TOKENS, prompt, context)
}

fn budget(
    body: &Map<String, Value>,
    name: &str,
    default: u32,
    prompt: usize,
    context: u32,
) -> Result<u32, ApiError> {
    let left = u32::try_from(prompt)
        .ok()
        .and_then(|prompt| context.checked_sub(prompt))
        .filter(|&left| left > 0)
        .ok_or_else(|| {
            let most = context.saturating_sub(1);
            let message = format!(
                "prompt exceeds the context window: {prompt} tokens > {most} maximum input tokens"
            );
            ApiError::new(400, "context_length_exceeded", message)
        })?;
    let asked = match given(body, name) {
        None => u64::from(default),
        Some(value) => value
            .as_u64()
            .filter(|&tokens| tokens > 0)
            .ok_or_else(|| ApiError::invalid(format!("{name} must be a positive integer")))?,
    };
    Ok(u32::try_from(asked).map_or(left, |asked| asked.min(left)))
}

#[cfg(test)]
mod tests;
