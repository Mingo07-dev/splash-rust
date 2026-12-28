//! A request to generate, read into what the engine and the answer need.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/frontend.py (Apache-2.0; see NOTICE).

use serde_json::{Map, Value};

use crate::answer::Kind;
use crate::chat::Chat;
use crate::error::ApiError;
use crate::fields::{self, Delivery, Generation, given};
use crate::log::Thinking;
use crate::output::{Format, Opening};

pub(super) struct Request {
    pub kind: Kind,
    pub prompt: Vec<u32>,
    pub max_tokens: u32,
    pub generation: Generation,
    pub delivery: Delivery,
    pub format: Format,
    /// What the log says of a chat's reasoning.
    pub thinking: Option<Thinking>,
}

impl Request {
    /// Reads `body` for a model of `context` tokens.
    pub fn read(
        kind: Kind,
        chat: &Chat,
        context: u32,
        body: &Map<String, Value>,
    ) -> Result<Self, ApiError> {
        match kind {
            Kind::Chat => Self::chat(chat, context, body),
            Kind::Text => Self::text(chat, context, body),
        }
    }

    fn chat(chat: &Chat, context: u32, body: &Map<String, Value>) -> Result<Self, ApiError> {
        let delivery = fields::delivery(body)?;
        let generation = fields::generation(body, &chat.format().default_sampling())?;
        fields::check_chat(body)?;
        let rendered = chat.render(body)?;
        let tools = fields::callable_tools(body)?;
        let prompt = chat.ids(&rendered);
        let on = match rendered.opening {
            Opening::Reasoning => Some(true),
            Opening::Answer => Some(false),
            Opening::Header | Opening::HeaderUnseen | Opening::Message => None,
        };
        // The renderer refuses any effort but the few it knows.
        let effort = given(body, "reasoning_effort").and_then(Value::as_str);
        Ok(Self {
            kind: Kind::Chat,
            max_tokens: fields::chat_budget(body, prompt.len(), context)?,
            prompt,
            generation,
            delivery,
            format: Format::Chat {
                opening: rendered.opening,
                tools,
            },
            thinking: Some(Thinking {
                effort: effort.map(str::to_owned),
                on,
            }),
        })
    }

    fn text(chat: &Chat, context: u32, body: &Map<String, Value>) -> Result<Self, ApiError> {
        let delivery = fields::delivery(body)?;
        fields::check_text(body)?;
        let generation = fields::generation(body, &chat.format().default_sampling())?;
        let prompt = text_prompt(chat, body.get("prompt"))?;
        Ok(Self {
            kind: Kind::Text,
            max_tokens: fields::text_budget(body, prompt.len(), context)?,
            prompt,
            generation,
            delivery,
            format: Format::Text,
            thinking: None,
        })
    }
}

/// The prompt as given: a text, or the ids of its tokens.
fn text_prompt(chat: &Chat, prompt: Option<&Value>) -> Result<Vec<u32>, ApiError> {
    let shape = || ApiError::invalid("prompt must be one string or one array of token ids");
    let ids = match prompt {
        Some(Value::String(text)) => chat.raw_ids(text),
        Some(Value::Array(ids)) if ids.iter().all(|id| id.is_i64() || id.is_u64()) => ids
            .iter()
            .map(|id| known_token(chat, id))
            .collect::<Option<_>>()
            .ok_or_else(|| ApiError::invalid("prompt token ids must be in the vocabulary"))?,
        _ => return Err(shape()),
    };
    if ids.is_empty() {
        return Err(ApiError::invalid("prompt must not be empty"));
    }
    Ok(ids)
}

fn known_token(chat: &Chat, id: &Value) -> Option<u32> {
    let id = u32::try_from(id.as_u64()?).ok()?;
    ((id as usize) < chat.vocabulary_size()).then_some(id)
}
