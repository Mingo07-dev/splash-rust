//! Keeps a special token spelled in a request from being read as one: a mark
//! goes inside it before the template runs and comes out again after the prompt
//! has been split at the real ones.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/tokenization.py (Apache-2.0; see NOTICE).

use std::hash::{BuildHasher, Hasher, RandomState};

use serde_json::{Map, Value};

pub(super) struct Quoter {
    /// Unknown to clients, so that none can write it.
    mark: String,
    /// The added tokens of two characters or more.
    tokens: Vec<String>,
}

impl Quoter {
    pub fn new<'a>(tokens: impl Iterator<Item = &'a str>) -> Self {
        let random = || RandomState::new().build_hasher().finish();
        Self {
            mark: format!("__splash_quoted_{:016x}{:016x}__", random(), random()),
            tokens: tokens
                .filter(|token| token.chars().nth(1).is_some())
                .map(str::to_owned)
                .collect(),
        }
    }

    pub fn mark(&self) -> &str {
        &self.mark
    }

    /// Marks every string and key of `value`.
    pub fn quote_value(&self, value: &Value) -> Value {
        match value {
            Value::String(text) => Value::String(self.quote(text)),
            Value::Array(items) => items.iter().map(|item| self.quote_value(item)).collect(),
            Value::Object(map) => Value::Object(self.quote_map(map)),
            other => other.clone(),
        }
    }

    pub fn quote_map(&self, map: &Map<String, Value>) -> Map<String, Value> {
        map.iter()
            .map(|(key, value)| (self.quote(key), self.quote_value(value)))
            .collect()
    }

    /// Marks each place where a token is spelled, or begins to be where the
    /// string ends: what the template writes next could complete it.
    fn quote(&self, text: &str) -> String {
        // NUL is what templates and tokenizers may treat as an end.
        let text = text.replace('\0', "\u{FFFD}");
        let mut quoted = String::with_capacity(text.len());
        for (at, character) in text.char_indices() {
            quoted.push(character);
            let rest = &text[at..];
            let cut_off =
                |token: &str| rest.len() > character.len_utf8() && token.starts_with(rest);
            if self
                .tokens
                .iter()
                .any(|token| rest.starts_with(token.as_str()) || cut_off(token))
            {
                quoted.push_str(&self.mark);
            }
        }
        quoted
    }
}
