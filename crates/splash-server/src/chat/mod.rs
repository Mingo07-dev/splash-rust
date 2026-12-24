//! From a chat request to the prompt the model reads.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/frontend.py (Apache-2.0; see NOTICE).

mod messages;
mod options;
mod quote;

use serde_json::{Map, Value};
use splash_tokenizer::{ChatTemplate, ChatTemplateError, Tokenizer};

use crate::error::ApiError;
use quote::Quoter;

/// The model's tokenizer and chat template.
pub struct Chat {
    tokenizer: Tokenizer,
    template: ChatTemplate,
    quoter: Quoter,
}

/// A prompt as the template wrote it.
pub(crate) struct Rendered {
    /// With the quoting marks still in it.
    marked: String,
    mark: String,
    /// Whether the prompt ends inside the model's reasoning.
    #[cfg_attr(not(test), expect(dead_code, reason = "for the chat routes"))]
    pub thinking: bool,
}

impl Rendered {
    pub fn text(&self) -> String {
        self.marked.replace(&self.mark, "")
    }
}

impl Chat {
    pub fn new(tokenizer: Tokenizer, template: ChatTemplate) -> Self {
        let quoter = Quoter::new(tokenizer.added_tokens().map(|(text, _)| text));
        Self {
            tokenizer,
            template,
            quoter,
        }
    }

    /// The ids of a raw text, special tokens read as such.
    pub(crate) fn tokenize(&self, content: &str) -> Vec<u32> {
        self.tokenizer.encode(content, true)
    }

    /// The ids of a prompt: special only where the template wrote the token.
    #[cfg_attr(not(test), expect(dead_code, reason = "for the chat routes"))]
    pub(crate) fn ids(&self, rendered: &Rendered) -> Vec<u32> {
        self.tokenizer
            .encode_marked(&rendered.marked, &rendered.mark)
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
