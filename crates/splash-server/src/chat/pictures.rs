//! The places of a prompt's pictures.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! server/frontend.py (Apache-2.0; see NOTICE).

use splash_image::{Budget, Grid, ImageError, Picture, Processor};
use splash_tokenizer::Tokenizer;

use super::ChatFormat;
use crate::error::ApiError;

/// Why a model's chats can hold no pictures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("the model's vocabulary has no tokens for pictures")]
pub struct NoPictures;

/// How pictures stand in a prompt.
pub(super) struct Pads {
    pad: u32,
    /// Before and after a picture's pads, unless the template writes them.
    around: Option<[u32; 2]>,
    processor: Processor,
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
        let format = format.picture_format().ok_or(NoPictures)?;
        let id = |token| tokenizer.token_to_id(token).ok_or(NoPictures);
        let around = match format.around {
            Some([open, close]) => Some([id(open)?, id(close)?]),
            None => None,
        };
        Ok(Self {
            pad: id(format.pad)?,
            around,
            processor: format.processor,
            budget,
        })
    }

    /// Reads the headers of a picture's file.
    pub fn open<'a>(&self, file: &'a [u8]) -> Result<Picture<'a>, ImageError> {
        Picture::open(file, self.processor, self.budget)
    }

    /// The bytes of the pixels of pictures of these grids.
    pub fn pixel_bytes(&self, grids: &[Grid]) -> usize {
        let tokens: u32 = grids.iter().map(|grid| grid.tokens()).sum();
        let side = self.processor.token_side() as usize;
        tokens as usize * side * side * 3
    }

    /// Puts as many pads as each picture's grid has tokens where the template
    /// wrote one.
    pub fn widen(&self, ids: &[u32], grids: &[Grid]) -> Result<Widened, ApiError> {
        if ids.iter().filter(|&&id| id == self.pad).count() != grids.len() {
            return Err(ApiError::invalid(
                "image count does not match the rendered template",
            ));
        }
        let pads: usize = grids.iter().map(|grid| grid.tokens() as usize).sum();
        let mut widened = Vec::with_capacity(ids.len() + grids.len() + pads);
        let mut offsets = Vec::with_capacity(grids.len());
        let mut grids = grids.iter();
        let [open, close] = self.around.map_or([None; 2], |ids| ids.map(Some));
        for &id in ids {
            match (id == self.pad).then(|| grids.next()).flatten() {
                Some(grid) => {
                    widened.extend(open);
                    offsets.push(widened.len());
                    widened.resize(widened.len() + grid.tokens() as usize, self.pad);
                    widened.extend(close);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_template_that_writes_the_tokens_around_a_picture_gets_its_pads_alone() {
        let pads = Pads {
            pad: 7,
            around: None,
            processor: Processor::Qwen4,
            budget: Budget::default(),
        };
        let grids = [(2, 6), (2, 2)].map(|(height, width)| Grid { height, width });
        let wide = pads.widen(&[1, 7, 2, 7, 2], &grids).unwrap();
        assert_eq!(wide.ids, [1, 7, 7, 7, 2, 7, 2]);
        assert_eq!(wide.offsets, [1, 5]);
        // 32 pixels of a token each way.
        assert_eq!(pads.pixel_bytes(&grids), 4 * 32 * 32 * 3);
    }
}
