//! The places of a prompt's pictures.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! server/frontend.py (Apache-2.0; see NOTICE).

use splash_image::Budget;
use splash_tokenizer::Tokenizer;

use super::ChatFormat;
use crate::error::ApiError;

/// Why a model's chats can hold no pictures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("the model's vocabulary has no tokens for pictures")]
pub struct NoPictures;

/// How pictures stand in a prompt.
pub(super) struct Pads {
    /// Before a picture's pads.
    open: u32,
    pad: u32,
    /// After them.
    close: u32,
    budget: Budget,
}

/// A prompt with room for its pictures.
#[derive(Debug)]
pub(crate) struct Widened {
    pub ids: Vec<u32>,
    /// Where the first pad of each picture is.
    pub offsets: Vec<usize>,
}

impl Pads {
    pub fn new(
        format: ChatFormat,
        tokenizer: &Tokenizer,
        budget: Budget,
    ) -> Result<Self, NoPictures> {
        let tokens = format.picture_tokens().ok_or(NoPictures)?;
        let ids = tokens.map(|token| tokenizer.token_to_id(token));
        let [Some(open), Some(pad), Some(close)] = ids else {
            return Err(NoPictures);
        };
        Ok(Self {
            open,
            pad,
            close,
            budget,
        })
    }

    pub fn budget(&self) -> Budget {
        self.budget
    }

    /// Puts as many pads as `tokens` says for each picture where the template
    /// wrote one.
    pub fn widen(&self, ids: &[u32], tokens: &[u32]) -> Result<Widened, ApiError> {
        if ids.iter().filter(|&&id| id == self.pad).count() != tokens.len() {
            return Err(ApiError::invalid(
                "image count does not match the rendered template",
            ));
        }
        let pads: usize = tokens.iter().map(|&tokens| tokens as usize).sum();
        let mut widened = Vec::with_capacity(ids.len() + tokens.len() + pads);
        let mut offsets = Vec::with_capacity(tokens.len());
        let mut tokens = tokens.iter();
        for &id in ids {
            match (id == self.pad).then(|| tokens.next()).flatten() {
                Some(&tokens) => {
                    widened.push(self.open);
                    offsets.push(widened.len());
                    widened.resize(widened.len() + tokens as usize, self.pad);
                    widened.push(self.close);
                }
                None => widened.push(id),
            }
        }
        Ok(Widened {
            ids: widened,
            offsets,
        })
    }
}
