//! What sets the families' preparations of a picture apart.

use crate::ImageError;
use crate::error::MAX_ASPECT;
use crate::grid::{Tokens, nearest_grid, smart_resize};
use crate::resize::{BICUBIC, Filter, LANCZOS};

/// How a family of models takes its pictures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Processor {
    /// Muse Glimmer's: the grid of tokens nearest the picture's shape, never
    /// larger than the picture but by a rounding.
    Glimmer,
    /// Qwen3-VL's: at least 65,536 pixels, what is transparent on white.
    Qwen4,
}

impl Processor {
    /// The side in pixels of an image token: two patches.
    pub const fn token_side(self) -> u32 {
        match self {
            Self::Glimmer => 28,
            Self::Qwen4 => 32,
        }
    }

    pub(crate) fn filter(self) -> &'static Filter {
        match self {
            Self::Glimmer => &LANCZOS,
            Self::Qwen4 => &BICUBIC,
        }
    }

    /// Whether what is transparent becomes white, not the colour it stores.
    pub(crate) fn shows_white(self) -> bool {
        match self {
            Self::Glimmer => false,
            Self::Qwen4 => true,
        }
    }

    /// The tokens of a picture stored as `height` by `width` pixels, both
    /// positive, that is shown with its sides swapped or not.
    pub(crate) fn tokens(
        self,
        (height, width): (u32, u32),
        swapped: bool,
        budget: Budget,
    ) -> Result<Tokens, ImageError> {
        match (self, swapped) {
            (Self::Glimmer, false) => nearest_grid(height, width, budget.tokens()),
            (Self::Glimmer, true) => nearest_grid(width, height, budget.tokens()),
            (Self::Qwen4, _) => {
                if height.max(width) as u64 > u64::from(MAX_ASPECT) * height.min(width) as u64 {
                    return Err(ImageError::AspectRatio);
                }
                let (rows, columns) = smart_resize(height, width, budget.max_pixels);
                Ok(if swapped {
                    (columns, rows)
                } else {
                    (rows, columns)
                })
            }
        }
    }
}

/// The most a picture may take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    max_pixels: u32,
}

impl Budget {
    /// The pixel caps upstream accepts for `--max-image-pixels`.
    pub const MAX_PIXELS: std::ops::RangeInclusive<u32> = 65_536..=4_194_304;

    /// The budget of a pixel cap.
    pub fn from_max_pixels(max_pixels: u32) -> Option<Self> {
        Self::MAX_PIXELS
            .contains(&max_pixels)
            .then_some(Self { max_pixels })
    }

    /// The most image tokens, counted as upstream does in 16-pixel patches
    /// whatever the family's are.
    pub(crate) fn tokens(self) -> u32 {
        self.max_pixels / 256 / 4
    }
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            max_pixels: *Self::MAX_PIXELS.end(),
        }
    }
}
