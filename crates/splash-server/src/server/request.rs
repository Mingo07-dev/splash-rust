//! A request to generate, read into what the engine and the answer need.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee) and 1.9.1-m1.1
//! (353ce8f3), server/frontend.py (Apache-2.0; see NOTICE).

use serde_json::{Map, Value};

use super::client::{Client, Interruption};
use super::{State, pictures};
use crate::answer::Kind;
use crate::chat::Chat;
use crate::engine::Picture;
use crate::error::ApiError;
use crate::fields::{self, Delivery, Generation, given};
use crate::http::Body;
use crate::log::Thinking;
use crate::memory::Reserved;
use crate::output::{Format, Opening};

pub(super) struct Request {
    pub kind: Kind,
    pub prompt: Vec<u32>,
    pub pictures: Vec<Picture>,
    /// The memory of the pictures.
    pub held: Option<Reserved>,
    pub max_tokens: u32,
    pub generation: Generation,
    pub delivery: Delivery,
    pub format: Format,
    /// What the log says of a chat's reasoning.
    pub thinking: Option<Thinking>,
}

impl Request {
    /// Reads what was `sent`, for as long as its client waits.
    pub fn read(
        kind: Kind,
        state: &State,
        sent: &Body,
        client: &mut Client,
    ) -> Result<Self, Interruption> {
        match kind {
            Kind::Chat => Self::chat(state, sent, client),
            Kind::Text => Ok(Self::text(state, &sent.fields, client)?),
        }
    }

    /// The pictures come in the order of their cost: how many, what their
    /// headers say, and their pixels once all else is right.
    fn chat(state: &State, sent: &Body, client: &mut Client) -> Result<Self, Interruption> {
        let (chat, body) = (&state.chat, &sent.fields);
        let delivery = fields::delivery(body)?;
        let generation = fields::generation(body, &chat.format().default_sampling())?;
        client.waits(generation.timeout);
        fields::check_chat(body)?;
        let mut conversation = chat.read(body)?;
        let urls = std::mem::take(&mut conversation.pictures);
        sent.check_text(&urls)?;
        let grids = pictures::measure(state, &urls, client)?;
        let rendered = chat.render(body, conversation)?;
        let tools = fields::callable_tools(body)?;
        let prompt = chat.widen(chat.ids(&rendered), &grids)?;
        let context = state.engine.context_length();
        let max_tokens = fields::chat_budget(body, prompt.ids.len(), context)?;
        let (pictures, held) = pictures::prepare(state, &urls, &grids, &prompt.offsets, client)?;
        let on = match rendered.opening {
            Opening::Reasoning => Some(true),
            Opening::Answer => Some(false),
            Opening::Bracketed { thinking } => Some(thinking),
            Opening::Header | Opening::HeaderUnseen | Opening::Message => None,
        };
        // The renderer refuses any effort but the few it knows.
        let effort = given(body, "reasoning_effort").and_then(Value::as_str);
        Ok(Self {
            kind: Kind::Chat,
            max_tokens,
            prompt: prompt.ids,
            pictures,
            held,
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

    fn text(
        state: &State,
        body: &Map<String, Value>,
        client: &mut Client,
    ) -> Result<Self, ApiError> {
        let chat = &state.chat;
        let delivery = fields::delivery(body)?;
        fields::check_text(body)?;
        let generation = fields::generation(body, &chat.format().default_sampling())?;
        client.waits(generation.timeout);
        let prompt = text_prompt(chat, body.get("prompt"))?;
        let context = state.engine.context_length();
        Ok(Self {
            kind: Kind::Text,
            max_tokens: fields::text_budget(body, prompt.len(), context)?,
            prompt,
            pictures: Vec::new(),
            held: None,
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
