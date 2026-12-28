//! The pictures of a request, prepared as Muse Glimmer's processor prepares
//! them: upright, in RGB, resized with Lanczos into the grid of 28-pixel tokens
//! nearest their shape. Translated from `server/images.py` of paperniuk/splash
//! 1.9.1-m1.1 (Apache-2.0; see NOTICE); the decoding is that of its Pillow.
//!
//! Every file here is untrusted: its format, size and cost are read by this
//! crate before any decoder sees it, and no decoder gets more of a file than
//! the chunks its pixels need.

mod data_url;
mod digest;
mod error;
mod gif;
mod grid;
mod imageio;
mod jpeg;
mod orientation;
mod picture;
mod png;
mod resize;
mod webp;
mod zlib;

pub use data_url::decode_data_url;
pub use error::ImageError;

use error::{MAX_JPEG_SOURCE_PIXELS, MAX_SOURCE_PIXELS};
use picture::Rgb;

/// Past this many pixels Pillow refuses a file before upstream looks at it.
const DECOMPRESSION_BOMB: u64 = 178_956_970;

/// The most image tokens a picture may take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    tokens: u32,
}

impl Budget {
    /// The pixel caps upstream accepts for `--max-image-pixels`.
    pub const MAX_PIXELS: std::ops::RangeInclusive<u32> = 65_536..=4_194_304;

    /// The budget of a pixel cap, counted as upstream does in 16-pixel patches.
    pub fn from_max_pixels(max_pixels: u32) -> Option<Self> {
        Self::MAX_PIXELS.contains(&max_pixels).then_some(Self {
            tokens: max_pixels / 256 / 4,
        })
    }
}

impl Default for Budget {
    fn default() -> Self {
        Self { tokens: 4096 }
    }
}

/// The patches of a prepared picture, both even.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    pub height: u32,
    pub width: u32,
}

impl Grid {
    /// The image tokens of the prompt the picture takes.
    pub fn tokens(self) -> u32 {
        self.height / 2 * (self.width / 2)
    }
}

/// A picture as the vision tower takes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedImage {
    pub grid: Grid,
    /// 14 pixels a patch each way, rows top to bottom, three bytes a pixel.
    pub pixels: Vec<u8>,
    /// The first 16 bytes of the SHA-256 of the grid and the pixels.
    pub digest: [u8; 16],
}

enum Source<'a> {
    Jpeg(Box<jpeg::Jpeg<'a>>),
    Png(png::Png<'a>),
    Gif(gif::Gif<'a>),
    Webp(webp::Webp<'a>),
}

/// A picture whose headers have been read and whose cost is bounded.
pub struct Picture<'a> {
    source: Source<'a>,
    /// Width and height as stored.
    size: (u32, u32),
    orientation: u8,
    /// Rows and columns of tokens.
    tokens: grid::Tokens,
}

impl<'a> Picture<'a> {
    /// Reads the headers of a file: no pixel is decoded.
    pub fn open(payload: &'a [u8], budget: Budget) -> Result<Self, ImageError> {
        let unprocessable = ImageError::Unprocessable;
        let (source, format) = if payload.starts_with(&[0xff, 0xd8]) {
            let jpeg = jpeg::Jpeg::parse(payload).map_err(|_| unprocessable)?;
            (Source::Jpeg(Box::new(jpeg)), "JPEG")
        } else if payload.starts_with(png::SIGNATURE) {
            let png = png::Png::parse(payload).map_err(|_| unprocessable)?;
            (Source::Png(png), "PNG")
        } else if webp::is_webp(payload) {
            let webp = webp::Webp::parse(payload).map_err(|_| unprocessable)?;
            (Source::Webp(webp), "WEBP")
        } else if gif::SIGNATURES.iter().any(|s| payload.starts_with(s)) {
            let gif = gif::Gif::parse(payload).map_err(|_| unprocessable)?;
            (Source::Gif(gif), "GIF")
        } else {
            return Err(unprocessable);
        };
        let size = match &source {
            Source::Jpeg(jpeg) => jpeg.size(),
            Source::Png(png) => png.size(),
            Source::Gif(gif) => gif.size(),
            Source::Webp(webp) => webp.size(),
        };
        let (width, height) = size;
        let pixels = u64::from(width) * u64::from(height);
        if pixels == 0 || pixels > DECOMPRESSION_BOMB {
            return Err(unprocessable);
        }
        // Upstream takes a larger JPEG and decodes it reduced; this does not.
        if format == "JPEG" && pixels > MAX_JPEG_SOURCE_PIXELS {
            return Err(ImageError::JpegPixels { pixels });
        }
        if pixels > MAX_SOURCE_PIXELS {
            return Err(ImageError::SourcePixels { pixels, format });
        }
        // Upstream sizes the picture as stored and turned before it decodes.
        grid::nearest_grid(height, width, budget.tokens)?;
        grid::nearest_grid(width, height, budget.tokens)?;
        let orientation = match &source {
            Source::Jpeg(jpeg) => jpeg.orientation(),
            // Corrupt image data cancels the tag. It is looked for here only
            // where the tag changes the grid: it costs an inflation.
            Source::Png(png) => match png.orientation() {
                tag if picture::swaps_sides(tag) && png.corrupt() => 1,
                tag => tag,
            },
            Source::Gif(_) => 1,
            Source::Webp(webp) => webp.orientation(),
        };
        let (width, height) = if picture::swaps_sides(orientation) {
            (height, width)
        } else {
            (width, height)
        };
        Ok(Self {
            source,
            size,
            orientation,
            tokens: grid::nearest_grid(height, width, budget.tokens)?,
        })
    }

    /// The patches the prepared picture will have.
    pub fn grid(&self) -> Grid {
        let (rows, columns) = self.tokens;
        Grid {
            height: rows * 2,
            width: columns * 2,
        }
    }

    /// Decodes, turns upright, resizes into the grid and takes the digest.
    pub fn prepare(&self) -> Result<PreparedImage, ImageError> {
        let (stored, corrupt) = self.decode().ok_or(ImageError::Unprocessable)?;
        let orientation = if corrupt { 1 } else { self.orientation };
        let upright = picture::upright(stored, orientation);
        let (rows, columns) = self.tokens;
        let side = grid::TOKEN_SIDE as usize;
        let resized = resize::lanczos(upright, columns as usize * side, rows as usize * side);
        let grid = self.grid();
        Ok(PreparedImage {
            grid,
            digest: digest::digest(grid.height, grid.width, &resized.data),
            pixels: resized.data,
        })
    }

    /// The pixels as stored, in RGB, and whether the image data was corrupt
    /// and yet is taken.
    fn decode(&self) -> Option<(Rgb, bool)> {
        let (width, height) = (self.size.0 as usize, self.size.1 as usize);
        let picture = match &self.source {
            Source::Jpeg(jpeg) => jpeg.decode().ok(),
            Source::Png(png) => {
                let (file, corrupt) = png.rebuilt().ok()?;
                return Some((imageio::decode(&file, width, height)?, corrupt));
            }
            Source::Gif(gif) => on_canvas(&gif.rebuilt().ok()?, self.size, gif.frame(), gif.fill()),
            Source::Webp(webp) => on_canvas(&webp.rebuilt().ok()?, self.size, webp.frame(), [0; 3]),
        };
        Some((picture?, false))
    }
}

/// The picture of `file`, placed at `frame` (left, top, width, height) on a
/// canvas of one colour.
fn on_canvas(
    file: &[u8],
    canvas: (u32, u32),
    frame: (u32, u32, u32, u32),
    fill: [u8; 3],
) -> Option<Rgb> {
    let (width, height) = (canvas.0 as usize, canvas.1 as usize);
    let (left, top) = (frame.0 as usize, frame.1 as usize);
    let picture = imageio::decode(file, frame.2 as usize, frame.3 as usize)?;
    if (picture.width, picture.height) == (width, height) {
        return Some(picture);
    }
    let mut data = fill.repeat(width.checked_mul(height)?);
    for (row, pixels) in picture.data.chunks_exact(picture.width * 3).enumerate() {
        let start = ((top + row) * width + left) * 3;
        data.get_mut(start..start + pixels.len())?
            .copy_from_slice(pixels);
    }
    Some(Rgb {
        width,
        height,
        data,
    })
}

/// The picture of a file, decoded and resized within `budget`.
pub fn prepare(payload: &[u8], budget: Budget) -> Result<PreparedImage, ImageError> {
    Picture::open(payload, budget)?.prepare()
}

#[cfg(test)]
mod tests {
    use super::*;
    use png::push_chunk;

    /// A PNG of one row, with `extra` chunks before its data.
    fn png_row(
        width: u32,
        depth: u8,
        colour: u8,
        row: &[u8],
        extra: &[(&[u8; 4], &[u8])],
    ) -> Vec<u8> {
        let mut header = [width.to_be_bytes(), 1u32.to_be_bytes()].concat();
        header.extend([depth, colour, 0, 0, 0]);
        let mut file = png::SIGNATURE.to_vec();
        push_chunk(&mut file, b"IHDR", &header);
        for (kind, data) in extra {
            push_chunk(&mut file, kind, data);
        }
        let data = zlib::compress(&[&[0], row].concat()).unwrap();
        push_chunk(&mut file, b"IDAT", &data);
        push_chunk(&mut file, b"IEND", &[]);
        file
    }

    /// The pixels of a file as stored.
    fn stored(file: &[u8]) -> Vec<u8> {
        let picture = Picture::open(file, Budget::default()).unwrap();
        picture.decode().unwrap().0.data
    }

    /// A GIF of a `screen` by 1 canvas whose frame holds `indices` at `left`,
    /// with a palette of red, green, blue and white.
    fn gif_row(screen: u8, left: u8, indices: &[u8], transparent: Option<u8>) -> Vec<u8> {
        let mut file = b"GIF89a".to_vec();
        file.extend([screen, 0, 1, 0, 0x81, 0, 0]);
        file.extend([255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]);
        if let Some(index) = transparent {
            file.extend([b'!', 249, 4, 1, 0, 0, index, 0]);
        }
        file.extend([b',', left, 0, 0, 0, indices.len() as u8, 0, 1, 0, 0, 2]);
        // Codes of 3 bits: a clear before each index, then the end code.
        let codes = indices.iter().flat_map(|&index| [4, index]).chain([5]);
        let (mut bits, mut held, mut data) = (0u32, 0, Vec::new());
        for code in codes {
            bits |= u32::from(code) << held;
            held += 3;
            while held >= 8 {
                data.push(bits as u8);
                bits >>= 8;
                held -= 8;
            }
        }
        data.push(bits as u8);
        file.push(data.len() as u8);
        file.extend(data);
        file.extend([0, b';']);
        file
    }

    #[test]
    fn sixteen_bit_grey_is_clipped_and_other_samples_keep_their_high_byte() {
        let grey = png_row(2, 16, 0, &[0, 200, 2, 0], &[]);
        assert_eq!(stored(&grey), [200, 200, 200, 255, 255, 255]);
        let with_alpha = png_row(1, 16, 4, &[2, 1, 0, 0], &[]);
        assert_eq!(stored(&with_alpha), [2, 2, 2]);
        let colour = png_row(1, 16, 2, &[0, 200, 2, 9, 255, 0], &[]);
        assert_eq!(stored(&colour), [0, 2, 255]);
    }

    #[test]
    fn a_transparent_pixel_shows_the_colour_it_stores() {
        assert_eq!(
            stored(&gif_row(2, 0, &[1, 2], Some(1))),
            [0, 255, 0, 0, 0, 255]
        );
        let keyed = png_row(2, 8, 0, &[7, 9], &[(b"tRNS", &[0, 7])]);
        assert_eq!(stored(&keyed), [7, 7, 7, 9, 9, 9]);
    }

    #[test]
    fn a_frame_smaller_than_its_canvas_lies_on_the_colour_pillow_fills_it_with() {
        let transparent = gif_row(3, 1, &[2], Some(3));
        assert_eq!(
            stored(&transparent),
            [255, 255, 255, 0, 0, 255, 255, 255, 255]
        );
        let opaque = gif_row(2, 1, &[2], None);
        assert_eq!(stored(&opaque), [255, 0, 0, 0, 0, 255]);
    }

    /// A TIFF block whose one tag is an orientation of 6.
    const TURNED: &[u8] = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0";
    const XMP: &[u8] = b"<x:xmpmeta tiff:Orientation=\"6\"/>";

    /// The grid of a file's header, in tokens.
    fn grid_of(file: &[u8]) -> Grid {
        Picture::open(file, Budget::default()).unwrap().grid()
    }

    #[test]
    fn a_png_is_turned_by_its_exif_or_else_its_xmp() {
        let row = [0; 56];
        let tall = Grid {
            height: 4,
            width: 2,
        };
        let exif = png_row(56, 8, 0, &row, &[(b"eXIf", TURNED)]);
        assert_eq!(grid_of(&exif), tall);
        let text = [b"XML:com.adobe.xmp\0".as_slice(), XMP].concat();
        let xmp = png_row(56, 8, 0, &row, &[(b"tEXt", &text)]);
        assert_eq!(grid_of(&xmp), tall);
        let prepared = prepare(&exif, Budget::default()).unwrap();
        assert_eq!(prepared.grid, tall);
        assert_eq!(prepared.pixels.len(), 56 * 28 * 3);
    }

    #[test]
    fn a_webp_is_turned_by_its_exif_or_else_its_xmp() {
        // A lossless bitstream's header, of 56 by 1 pixels.
        let bitstream: [u8; 5] = [0x2f, 55, 0, 0, 0];
        let tall = Grid {
            height: 4,
            width: 2,
        };
        for (flag, kind, data) in [(0x08, b"EXIF", TURNED), (0x04, b"XMP ", XMP)] {
            let mut chunks = b"WEBPVP8X\x0a\0\0\0".to_vec();
            chunks.extend([flag, 0, 0, 0, 55, 0, 0, 0, 0, 0]);
            for (kind, data) in [(b"VP8L", bitstream.as_slice()), (kind, data)] {
                chunks.extend(kind);
                chunks.extend((data.len() as u32).to_le_bytes());
                chunks.extend(data);
                chunks.resize(chunks.len() + data.len() % 2, 0);
            }
            let mut file = b"RIFF".to_vec();
            file.extend((chunks.len() as u32).to_le_bytes());
            file.extend(chunks);
            assert_eq!(grid_of(&file), tall, "{kind:?}");
        }
    }

    /// The decoder alone, before the resize, against libjpeg's pixels.
    #[test]
    #[ignore = "needs testdata/oracle/glimmer/vision"]
    fn random_jpegs_decode_as_libjpeg_does() {
        let oracle = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/oracle/glimmer/vision");
        let mut checked = 0;
        for entry in std::fs::read_dir(oracle.join("decoded")).unwrap() {
            let expected = entry.unwrap().path();
            let name = expected.file_stem().unwrap().to_str().unwrap();
            let file = std::fs::read(oracle.join(format!("sweep/{name}.jpg"))).unwrap();
            assert!(stored(&file) == std::fs::read(&expected).unwrap(), "{name}");
            checked += 1;
        }
        assert_eq!(checked, 200);
    }

    #[test]
    fn a_picture_over_a_limit_is_refused_by_its_header() {
        let sized = |width: u32, height: u32| {
            let mut file = png_row(1, 8, 0, &[0], &[]);
            let mut header = [width.to_be_bytes(), height.to_be_bytes()].concat();
            header.extend([8, 0, 0, 0, 0]);
            let mut chunk = Vec::new();
            push_chunk(&mut chunk, b"IHDR", &header);
            file[8..8 + chunk.len()].copy_from_slice(&chunk);
            Picture::open(&file, Budget::default()).err()
        };
        let over = ImageError::SourcePixels {
            pixels: 36_000_000,
            format: "PNG",
        };
        assert_eq!(sized(6000, 6000), Some(over));
        assert_eq!(sized(40_000, 40_000), Some(ImageError::Unprocessable));
        assert_eq!(sized(0, 7), Some(ImageError::Unprocessable));
        assert_eq!(
            sized(200_000, 1),
            Some(ImageError::TooNarrow { tokens: 4096 })
        );
        assert_eq!(Budget::from_max_pixels(65_535), None);
    }
}
