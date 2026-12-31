//! What sets the families' preparations of a picture apart.

use crate::error::MAX_ASPECT;
use crate::grid::{Tokens, nearest_grid, smart_resize, within_side};
use crate::picture::Rgb;
use crate::resize::{BICUBIC, LANCZOS, resize};
use crate::{Grid, ImageError, cubic};

/// How a family of models takes its pictures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Processor {
    /// Muse Glimmer's: the grid of tokens nearest the picture's shape, never
    /// larger than the picture but by a rounding.
    Glimmer,
    /// Qwen3-VL's: at least 65,536 pixels, what is transparent on white.
    Qwen4,
    /// Pixtral's as NemoChonk has it: as large as it is up to 1,540 pixels a
    /// side, what is transparent on white, a token after each row but the last.
    NemoChonk,
}

impl Processor {
    /// The side in pixels of an image token: two patches.
    pub const fn token_side(self) -> u32 {
        match self {
            Self::Glimmer | Self::NemoChonk => 28,
            Self::Qwen4 => 32,
        }
    }

    /// The bytes of the pixels of a prepared picture of this grid.
    pub fn pixel_bytes(self, grid: Grid) -> usize {
        let pixel = match self {
            Self::Glimmer | Self::Qwen4 => 3,
            Self::NemoChonk => 3 * size_of::<f32>(),
        };
        let patch = self.token_side() as usize / 2;
        grid.height as usize * grid.width as usize * patch * patch * pixel
    }

    /// The pixels of `picture` at `width` by `height`, as
    /// [`PreparedImage`](crate::PreparedImage) holds them.
    pub(crate) fn resized(self, picture: Rgb, width: usize, height: usize) -> Vec<u8> {
        match self {
            Self::Glimmer => resize(picture, width, height, &LANCZOS).data,
            Self::Qwen4 => resize(picture, width, height, &BICUBIC).data,
            Self::NemoChonk => {
                let values = cubic::resize(&picture, width, height);
                values.into_iter().flat_map(f32::to_le_bytes).collect()
            }
        }
    }

    /// Whether a token ends each row of a picture's but the last.
    pub(crate) fn breaks_rows(self) -> bool {
        match self {
            Self::Glimmer | Self::Qwen4 => false,
            Self::NemoChonk => true,
        }
    }

    /// Whether what is transparent becomes white, not the colour it stores.
    pub(crate) fn shows_white(self) -> bool {
        match self {
            Self::Glimmer => false,
            Self::Qwen4 | Self::NemoChonk => true,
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
            (Self::NemoChonk, false) => Ok(within_side(height, width, budget.max_pixels)),
            (Self::NemoChonk, true) => Ok(within_side(width, height, budget.max_pixels)),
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
