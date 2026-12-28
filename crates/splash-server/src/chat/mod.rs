//! From a chat request to the prompt the model reads.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/frontend.py (Apache-2.0; see NOTICE).

mod format;
mod messages;
mod options;
mod quote;

use serde_json::{Map, Value};
use splash_tokenizer::{ChatTemplate, ChatTemplateError, Tokenizer};

use crate::error::ApiError;
use crate::output::Tag;
pub use format::ChatFormat;
use quote::Quoter;

/// The model's tokenizer and chat template.
pub struct Chat {
    format: ChatFormat,
    tokenizer: Tokenizer,
    template: ChatTemplate,
    quoter: Quoter,
    /// The tokens that mean something in an answer.
    tags: Vec<(Tag, u32)>,
}

/// A prompt as the template wrote it.
pub(crate) struct Rendered {
    /// With the quoting marks still in it.
    marked: String,
    mark: String,
    /// Whether the prompt ends inside the model's reasoning.
    pub thinking: bool,
}

impl Rendered {
    pub fn text(&self) -> String {
        self.marked.replace(&self.mark, "")
    }
}

impl Chat {
    pub fn new(format: ChatFormat, tokenizer: Tokenizer, template: ChatTemplate) -> Self {
        let quoter = Quoter::new(tokenizer.added_tokens().map(|(text, _)| text));
        let tags = Tag::ALL
            .into_iter()
            .filter_map(|tag| Some((tag, tokenizer.token_to_id(tag.text())?)))
            .collect();
        Self {
            format,
            tokenizer,
            template,
            quoter,
            tags,
        }
    }

    pub(crate) fn format(&self) -> ChatFormat {
        self.format
    }

    /// The ids of a raw text, special tokens read as such.
    pub(crate) fn tokenize(&self, content: &str) -> Vec<u32> {
        self.tokenizer.encode(content, true)
    }

    /// As `tokenize`, after the token the model begins a raw text with, if any.
    pub(crate) fn raw_ids(&self, content: &str) -> Vec<u32> {
        self.tokenizer.encode_raw(content)
    }

    /// The ids of a prompt: special only where the template wrote the token.
    pub(crate) fn ids(&self, rendered: &Rendered) -> Vec<u32> {
        self.tokenizer
            .encode_marked(&rendered.marked, &rendered.mark)
    }

    /// Ids run from 0 to one less than this.
    pub(crate) fn vocabulary_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    /// What token `id` is to the output's parsers, if not just text.
    pub(crate) fn tag(&self, id: u32) -> Option<Tag> {
        self.tags
            .iter()
            .find_map(|&(tag, tag_id)| (tag_id == id).then_some(tag))
    }

    /// The bytes token `id` adds to a text: none for a control token.
    pub(crate) fn text_bytes(&self, id: u32) -> Vec<u8> {
        if self.tokenizer.is_special(id) {
            return Vec::new();
        }
        self.tokenizer.token_bytes(id).unwrap_or_default()
    }

    /// Renders the chat request `body`.
    pub(crate) fn render(&self, body: &Map<String, Value>) -> Result<Rendered, ApiError> {
        let messages = Value::Array(messages::normalize(body.get("messages"))?);
        let mut options = options::render_options(body)?;
        options.tools = options.tools.map(|tools| self.quoter.quote_value(&tools));
        options.kwargs = self.quoter.quote_map(&options.kwargs);
        let marked = self
            .template
            .render(&self.quoter.quote_value(&messages), &options)
            .map_err(render_error)?;
        let thinking =
            options.add_generation_prompt && marked.rfind("<think>") > marked.rfind("</think>");
        Ok(Rendered {
            marked,
            mark: self.quoter.mark().to_owned(),
            thinking,
        })
    }
}

/// The template's complaint, without the context some errors add after it.
fn render_error(error: ChatTemplateError) -> ApiError {
    let said = match error {
        ChatTemplateError::Render(said) => said,
        other => other.to_string(),
    };
    let first = said.lines().next().unwrap_or_default();
    ApiError::invalid(format!("messages could not be rendered: {first}"))
}

#[cfg(test)]
mod tests;
