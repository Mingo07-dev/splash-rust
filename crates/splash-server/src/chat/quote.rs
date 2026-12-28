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
    /// The added tokens of two characters or more, and what else is to stay as
    /// a client wrote it, without those that another of them begins.
    tokens: Vec<String>,
}

impl Quoter {
    pub fn new<'a>(tokens: impl Iterator<Item = &'a str>) -> Self {
        let random = || RandomState::new().build_hasher().finish();
        let mut tokens: Vec<String> = tokens
            .filter(|token| token.chars().nth(1).is_some())
            .map(str::to_owned)
            .collect();
        // Where a token is spelled, or begins to be, so is each that begins it:
        // of Muse Glimmer's 2,000, tried at every character, a few remain.
        tokens.sort_unstable();
        tokens.dedup_by(|token, kept| token.starts_with(kept.as_str()));
        Self {
            mark: format!("__splash_quoted_{:016x}{:016x}__", random(), random()),
            tokens,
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
            let begins = |token: &String| rest.starts_with(token) || token.starts_with(rest);
            if self.tokens.iter().any(begins) {
                quoted.push_str(&self.mark);
            }
        }
        quoted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every text of up to six of these letters is marked where the rule says
    /// so for each token by itself.
    #[test]
    fn a_token_that_another_begins_needs_no_look_of_its_own() {
        let tokens = ["<|ab|>", "<|", "<|a", "ab", "b<a", "b<", "<", "é|", "é|a"];
        let quoter = Quoter::new(tokens.into_iter());
        assert_eq!(quoter.tokens, ["<|", "ab", "b<", "é|"]);
        let letters = ['<', '|', 'a', 'b', 'é'];
        let mut texts = vec![String::new()];
        for _ in 0..6 {
            let longer = |text: &String| letters.map(|letter| format!("{text}{letter}"));
            texts.extend(texts.iter().flat_map(longer).collect::<Vec<_>>());
            texts.sort_unstable();
            texts.dedup();
        }
        let asked = tokens.into_iter().filter(|token| token.chars().count() > 1);
        let asked: Vec<&str> = asked.collect();
        for text in &texts {
            let marked = text.char_indices().map(|(at, letter)| {
                let rest = &text[at..];
                let spelled = |token: &&str| rest.starts_with(token) || token.starts_with(rest);
                let mark = if asked.iter().any(spelled) {
                    quoter.mark()
                } else {
                    ""
                };
                format!("{letter}{mark}")
            });
            assert_eq!(quoter.quote(text), marked.collect::<String>(), "{text}");
        }
    }
}
