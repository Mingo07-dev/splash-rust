//! Why a picture is refused, in upstream's words.

use std::fmt;

/// The source pixels a PNG, WebP or GIF may hold, and a JPEG decoded at its size.
pub(crate) const MAX_SOURCE_PIXELS: u64 = 32 * 1024 * 1024;
/// The source pixels of a JPEG that upstream decodes reduced.
pub(crate) const MAX_JPEG_SOURCE_PIXELS: u64 = 2 * MAX_SOURCE_PIXELS;

/// The longer side of a picture over its shorter one, where a family has a limit.
pub(crate) const MAX_ASPECT: u32 = 200;

/// A refused picture. Its text is the one splash-m1 1.9.1-m1.1 answers with,
/// which clients act on; it never holds bytes of the picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageError {
    NotDataUrl,
    NotBase64,
    BadBase64,
    TooLarge,
    /// A file that is corrupt, of a kind not taken, or too costly to decode.
    Unprocessable,
    /// More pixels than a picture of this format may hold.
    SourcePixels {
        pixels: u64,
        format: &'static str,
    },
    /// More pixels than even upstream takes of a JPEG.
    JpegPixels {
        pixels: u64,
    },
    /// A strip longer than a family takes, however few pixels it has.
    AspectRatio,
    /// A strip whose single row of tokens exceeds the budget.
    TooNarrow {
        tokens: u32,
    },
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NotDataUrl => f.write_str("only data: image URLs are supported"),
            Self::NotBase64 => f.write_str("image data URLs must be base64-encoded"),
            Self::BadBase64 => f.write_str("image data URL is not valid base64"),
            Self::TooLarge => f.write_str("image exceeds the size limit"),
            Self::Unprocessable => f.write_str("Could not process image"),
            Self::SourcePixels { pixels, format } => write!(
                f,
                "source image exceeds the pixel limit: {pixels} pixels > {MAX_SOURCE_PIXELS} \
                 for a {format} image, {MAX_JPEG_SOURCE_PIXELS} for a JPEG"
            ),
            Self::JpegPixels { pixels } => write!(
                f,
                "source image exceeds the pixel limit: {pixels} pixels > \
                 {MAX_JPEG_SOURCE_PIXELS} for a JPEG image"
            ),
            Self::AspectRatio => {
                write!(f, "absolute aspect ratio must be at most {MAX_ASPECT}")
            }
            Self::TooNarrow { tokens } => write!(
                f,
                "image is too narrow: one row of 28-pixel tokens along it exceeds the limit \
                 of {tokens} tokens an image"
            ),
        }
    }
}

impl std::error::Error for ImageError {}
