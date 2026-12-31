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
    /// Before a picture's pads, unless the template writes it.
    before: Option<u32>,
    /// In the places of a picture's tokens that end a row.
    row_break: u32,
    /// After a picture's pads, unless the template writes it.
    after: Option<u32>,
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
        let pad = id(format.pad)?;
        Ok(Self {
            pad,
            before: format.before.map(id).transpose()?,
            row_break: format.row_break.map_or(Ok(pad), id)?,
            after: format.after.map(id).transpose()?,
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
        let bytes = |&grid| self.processor.pixel_bytes(grid);
        grids.iter().map(bytes).sum()
    }

    /// Puts the tokens of each picture's grid, pads and what ends their rows,
    /// where the template wrote one pad.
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
        for &id in ids {
            match (id == self.pad).then(|| grids.next()).flatten() {
                Some(grid) => {
                    widened.extend(self.before);
                    offsets.push(widened.len());
                    widened.extend((0..grid.tokens()).map(|at| {
                        if grid.is_break(at) {
                            self.row_break
                        } else {
                            self.pad
                        }
                    }));
                    widened.extend(self.after);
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

    /// Pads of 7 with nothing around them.
    fn bare(processor: Processor) -> Pads {
        Pads {
            pad: 7,
            before: None,
            row_break: 7,
            after: None,
            processor,
            budget: Budget::default(),
        }
    }

    #[test]
    fn a_template_that_writes_the_tokens_around_a_picture_gets_its_pads_alone() {
        let pads = bare(Processor::Qwen4);
        let grids = [(2, 6), (2, 2)].map(|(height, width)| Grid {
            height,
            width,
            breaks: false,
        });
        let wide = pads.widen(&[1, 7, 2, 7, 2], &grids).unwrap();
        assert_eq!(wide.ids, [1, 7, 7, 7, 2, 7, 2]);
        assert_eq!(wide.offsets, [1, 5]);
        // 32 pixels of a token each way.
        assert_eq!(pads.pixel_bytes(&grids), 4 * 32 * 32 * 3);
    }

    #[test]
    fn a_token_ends_each_row_but_the_last_and_another_the_picture() {
        let pads = Pads {
            row_break: 8,
            after: Some(9),
            ..bare(Processor::NemoChonk)
        };
        let grids = [(4, 6), (2, 2)].map(|(height, width)| Grid {
            height,
            width,
            breaks: true,
        });
        let wide = pads.widen(&[1, 7, 2, 7], &grids).unwrap();
        assert_eq!(wide.ids, [1, 7, 7, 7, 8, 7, 7, 7, 9, 2, 7, 9]);
        assert_eq!(wide.offsets, [1, 10]);
        // 28 pixels of a token each way, of three values in fp32.
        assert_eq!(pads.pixel_bytes(&grids), 7 * 28 * 28 * 12);
    }
}
