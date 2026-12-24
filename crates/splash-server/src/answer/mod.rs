//! The bodies a generation is answered with: whole, or a chunk at a time.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/dialects/openai.py (Apache-2.0; see NOTICE). Changes: no `metrics`
//! beside `timings`, no logprobs.

mod reader;
mod tally;

use std::hash::{BuildHasher, Hasher, RandomState};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};

use crate::output::Delta;
pub(crate) use reader::Reader;
pub(crate) use tally::Tally;

/// Which of OpenAI's routes is answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Chat,
    Text,
}

/// What names one answer; every chunk of it repeats this.
#[derive(Debug)]
pub(crate) struct Answer {
    kind: Kind,
    id: String,
    /// In seconds since 1970.
    created: u64,
    model: String,
}

/// An answer put back together from its deltas.
#[derive(Debug, Default)]
pub(crate) struct Message {
    reasoning: String,
    content: String,
    calls: Vec<Call>,
}

#[derive(Debug)]
struct Call {
    name: String,
    arguments: String,
}

impl Extend<Delta> for Message {
    fn extend<T: IntoIterator<Item = Delta>>(&mut self, deltas: T) {
        for delta in deltas {
            self.add(delta);
        }
    }
}

impl Message {
    fn add(&mut self, delta: Delta) {
        match delta {
            Delta::Reasoning(text) => self.reasoning.push_str(&text),
            Delta::Content(text) => self.content.push_str(&text),
            Delta::ToolStart { name, .. } => self.calls.push(Call {
                name,
                arguments: String::new(),
            }),
            Delta::ToolArguments { index, arguments } => {
                if let Some(call) = self.calls.get_mut(index) {
                    call.arguments.push_str(&arguments);
                }
            }
        }
    }
}

impl Answer {
    pub fn new(kind: Kind, model: String) -> Self {
        let random = || RandomState::new().build_hasher().finish();
        let since_1970 = SystemTime::now().duration_since(UNIX_EPOCH);
        Self {
            kind,
            id: format!("{:016x}{:016x}", random(), random()),
            created: since_1970.map_or(0, |time| time.as_secs()),
            model,
        }
    }

    /// The whole answer in one body.
    pub fn whole(&self, message: Message, finish_reason: &str, tally: &Tally) -> Value {
        let (object, choice) = match self.kind {
            Kind::Chat => {
                let choice = json!({
                    "index": 0,
                    "message": self.message(message),
                    "finish_reason": finish_reason,
                });
                ("chat.completion", choice)
            }
            Kind::Text => (
                "text_completion",
                text_choice(&message.content, Some(finish_reason)),
            ),
        };
        let mut body = self.body(object, json!([choice]));
        body.insert("usage".to_owned(), tally.usage());
        body.insert("timings".to_owned(), tally.timings());
        Value::Object(body)
    }

    fn message(&self, message: Message) -> Value {
        let mut fields = Map::new();
        fields.insert("role".to_owned(), "assistant".into());
        let content = Some(message.content).filter(|content| !content.is_empty());
        fields.insert("content".to_owned(), content.into());
        if !message.reasoning.is_empty() {
            fields.insert("reasoning_content".to_owned(), message.reasoning.into());
        }
        if !message.calls.is_empty() {
            let calls = message.calls.into_iter().enumerate().map(|(index, call)| {
                json!({
                    "id": self.call_id(index),
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                })
            });
            fields.insert("tool_calls".to_owned(), calls.collect());
        }
        Value::Object(fields)
    }

    /// What a chat stream opens with; a text stream has no such chunk.
    pub fn opening(&self) -> Option<Value> {
        (self.kind == Kind::Chat)
            .then(|| self.chat_chunk(json!({"role": "assistant", "content": ""}), None))
            .map(Value::Object)
    }

    pub fn piece(&self, delta: &Delta) -> Value {
        Value::Object(match (self.kind, delta) {
            (Kind::Text, Delta::Content(text)) => self.text_chunk(text, None),
            // Nothing else is read from a text completion.
            (Kind::Text, _) => self.text_chunk("", None),
            (Kind::Chat, delta) => self.chat_chunk(self.chat_delta(delta), None),
        })
    }

    fn chat_delta(&self, delta: &Delta) -> Value {
        match delta {
            Delta::Reasoning(text) => json!({"reasoning_content": text}),
            Delta::Content(text) => json!({"content": text}),
            Delta::ToolStart { index, name } => json!({"tool_calls": [{
                "index": index,
                "id": self.call_id(*index),
                "type": "function",
                "function": {"name": name},
            }]}),
            Delta::ToolArguments { index, arguments } => json!({"tool_calls": [{
                "index": index,
                "function": {"arguments": arguments},
            }]}),
        }
    }

    /// A chunk that adds nothing, for a client that waits.
    pub fn idle(&self) -> Value {
        Value::Object(self.empty_chunk(None))
    }

    /// The chunk that says why the answer ended.
    pub fn last(&self, finish_reason: &str, tally: &Tally) -> Value {
        let mut chunk = self.empty_chunk(Some(finish_reason));
        chunk.insert("timings".to_owned(), tally.timings());
        Value::Object(chunk)
    }

    /// The chunk after the last one, for a client that asked for the counts.
    pub fn usage(&self, tally: &Tally) -> Value {
        let mut chunk = self.body(self.chunk_object(), json!([]));
        chunk.insert("usage".to_owned(), tally.usage());
        Value::Object(chunk)
    }

    fn empty_chunk(&self, finish_reason: Option<&str>) -> Map<String, Value> {
        match self.kind {
            Kind::Chat => self.chat_chunk(json!({}), finish_reason),
            Kind::Text => self.text_chunk("", finish_reason),
        }
    }

    fn chat_chunk(&self, delta: Value, finish_reason: Option<&str>) -> Map<String, Value> {
        let choice = json!({"index": 0, "delta": delta, "finish_reason": finish_reason});
        self.body(self.chunk_object(), json!([choice]))
    }

    fn text_chunk(&self, text: &str, finish_reason: Option<&str>) -> Map<String, Value> {
        self.body(
            self.chunk_object(),
            json!([text_choice(text, finish_reason)]),
        )
    }

    fn chunk_object(&self) -> &'static str {
        match self.kind {
            Kind::Chat => "chat.completion.chunk",
            Kind::Text => "text_completion",
        }
    }

    fn body(&self, object: &str, choices: Value) -> Map<String, Value> {
        let prefix = match self.kind {
            Kind::Chat => "chatcmpl",
            Kind::Text => "cmpl",
        };
        Map::from_iter([
            ("id".to_owned(), format!("{prefix}-{}", self.id).into()),
            ("object".to_owned(), object.into()),
            ("created".to_owned(), self.created.into()),
            ("model".to_owned(), self.model.clone().into()),
            ("choices".to_owned(), choices),
        ])
    }

    /// A client names a call by this when it gives back its result.
    fn call_id(&self, index: usize) -> String {
        format!("call_{}_{index}", self.id)
    }
}

fn text_choice(text: &str, finish_reason: Option<&str>) -> Value {
    json!({"index": 0, "text": text, "logprobs": null, "finish_reason": finish_reason})
}

#[cfg(test)]
mod tests;
