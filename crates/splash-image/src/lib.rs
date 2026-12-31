//! The pictures of a request, prepared as the processor of the model's family
//! prepares them: upright, in RGB, resized into a grid of tokens. Translated from `server/images.py` of paperniuk/splash
//! 1.9.1-m1.1 (Apache-2.0; see NOTICE); the decoding is that of its Pillow.
//!
//! Every file here is untrusted: its format, size and cost are read by this
//! crate before any decoder sees it, and no decoder gets more of a file than
//! the chunks its pixels need.

mod cubic;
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
mod processor;
mod resize;
mod webp;
mod zlib;

pub use data_url::decode_data_url;
pub use error::ImageError;
pub use processor::{Budget, Processor};

use error::{MAX_JPEG_SOURCE_PIXELS, MAX_SOURCE_PIXELS};
use imageio::Opacity;
use picture::Rgb;

/// Past this many pixels Pillow refuses a file before upstream looks at it.
const DECOMPRESSION_BOMB: u64 = 178_956_970;

/// The patches of a prepared picture, both even.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    pub height: u32,
    pub width: u32,
    /// Whether a token ends each row of the picture's tokens but the last.
    pub breaks: bool,
}

impl Grid {
    /// The tokens of the prompt the picture takes, with those that end a row.
    pub fn tokens(self) -> u32 {
        let (rows, columns) = (self.height / 2, self.width / 2);
        rows * columns + if self.breaks { rows - 1 } else { 0 }
    }

    /// Whether the picture's token `at` is one that ends a row.
    pub fn is_break(self, at: u32) -> bool {
        let columns = self.width / 2;
        self.breaks && at % (columns + 1) == columns
    }
}

/// A picture as the vision tower takes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedImage {
    pub grid: Grid,
    /// Half a token a patch each way, rows top to bottom. A pixel is three
    /// bytes; NemoChonk's three little-endian fp32 values on the bytes' scale.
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
    processor: Processor,
    source: Source<'a>,
    /// Width and height as stored.
    size: (u32, u32),
    orientation: u8,
    /// Rows and columns of tokens.
    tokens: grid::Tokens,
}

impl<'a> Picture<'a> {
    /// Reads the headers of a file: no pixel is decoded.
    pub fn open(
        payload: &'a [u8],
        processor: Processor,
        budget: Budget,
    ) -> Result<Self, ImageError> {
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
        let tokens = |swapped| processor.tokens((height, width), swapped, budget);
        let (stored, turned) = (tokens(false)?, tokens(true)?);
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
        Ok(Self {
            processor,
            source,
            size,
            orientation,
            tokens: if picture::swaps_sides(orientation) {
                turned
            } else {
                stored
            },
        })
    }

    /// The patches the prepared picture will have.
    pub fn grid(&self) -> Grid {
        let (rows, columns) = self.tokens;
        Grid {
            height: rows * 2,
            width: columns * 2,
            breaks: self.processor.breaks_rows(),
        }
    }

    /// Decodes, turns upright, resizes into the grid and takes the digest.
    pub fn prepare(&self) -> Result<PreparedImage, ImageError> {
        let (stored, corrupt) = self.decode().ok_or(ImageError::Unprocessable)?;
        let orientation = if corrupt { 1 } else { self.orientation };
        let upright = picture::upright(stored, orientation);
        let (rows, columns) = self.tokens;
        let side = self.processor.token_side() as usize;
        let (width, height) = (columns as usize * side, rows as usize * side);
        let pixels = self.processor.resized(upright, width, height);
        let grid = self.grid();
        Ok(PreparedImage {
            grid,
            digest: digest::digest(grid.height, grid.width, &pixels),
            pixels,
        })
    }

    /// The pixels as stored, in RGB, on white if the processor wants what is
    /// transparent so, and whether the image data was corrupt
    /// and yet is taken.
    fn decode(&self) -> Option<(Rgb, bool)> {
        let (width, height) = (self.size.0 as usize, self.size.1 as usize);
        let white = self.processor.shows_white();
        let picture = match &self.source {
            Source::Jpeg(jpeg) => jpeg.decode().ok(),
            Source::Png(png) => {
                let (file, corrupt) = png.rebuilt(white).ok()?;
                let opacity = if white { png.opacity() } else { Opacity::Full };
                return Some((imageio::decode(&file, width, height, opacity)?, corrupt));
            }
            Source::Gif(gif) => on_canvas(
                &gif.rebuilt(white).ok()?,
                self.size,
                gif.frame(),
                gif.fill(white),
                Opacity::Full,
            ),
            Source::Webp(webp) => {
                let (opacity, fill) = if white && webp.has_alpha() {
                    (Opacity::Stored, [255; 3])
                } else {
                    (Opacity::Full, [0; 3])
                };
                on_canvas(
                    &webp.rebuilt().ok()?,
                    self.size,
                    webp.frame(),
                    fill,
                    opacity,
                )
            }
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
    opacity: Opacity,
) -> Option<Rgb> {
    let (width, height) = (canvas.0 as usize, canvas.1 as usize);
    let (left, top) = (frame.0 as usize, frame.1 as usize);
    let picture = imageio::decode(file, frame.2 as usize, frame.3 as usize, opacity)?;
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
pub fn prepare(
    payload: &[u8],
    processor: Processor,
    budget: Budget,
) -> Result<PreparedImage, ImageError> {
    Picture::open(payload, processor, budget)?.prepare()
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

    /// The pixels of a file before any resize.
    fn decoded(file: &[u8], processor: Processor) -> Vec<u8> {
        let picture = Picture::open(file, processor, Budget::default()).unwrap();
        picture.decode().unwrap().0.data
    }

    /// Those Muse Glimmer takes: as stored.
    fn stored(file: &[u8]) -> Vec<u8> {
        decoded(file, Processor::Glimmer)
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
    fn qwen_sees_white_through_a_transparent_pixel() {
        let on_white = |file: &[u8]| decoded(file, Processor::Qwen4);
        let keyed = gif_row(3, 0, &[1, 2], Some(1));
        assert_eq!(on_white(&keyed), [255, 255, 255, 0, 0, 255, 255, 255, 255]);
        let grey = png_row(2, 8, 0, &[7, 9], &[(b"tRNS", &[0, 7])]);
        assert_eq!(on_white(&grey), [255, 255, 255, 9, 9, 9]);
        let colours = [0; 6];
        let palette = [(b"PLTE", colours.as_slice()), (b"tRNS", &[0])];
        let indexed = png_row(2, 8, 3, &[0, 1], &palette);
        assert_eq!(on_white(&indexed), [255, 255, 255, 0, 0, 0]);
        let half = png_row(2, 8, 4, &[10, 128, 10, 255], &[]);
        assert_eq!(on_white(&half), [132, 132, 132, 10, 10, 10]);
    }

    #[test]
    fn a_key_before_the_header_is_no_key() {
        let mut file = png_row(1, 8, 2, &[1, 2, 3], &[]);
        let mut chunk = Vec::new();
        push_chunk(&mut chunk, b"tRNS", &[0, 1]);
        file.splice(8..8, chunk);
        assert_eq!(decoded(&file, Processor::Qwen4), [1, 2, 3]);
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

    #[test]
    fn a_token_ends_each_row_of_nemochonks_but_the_last() {
        let row = [0; 56];
        let turned = png_row(56, 8, 0, &row, &[(b"eXIf", TURNED)]);
        let prepared = prepare(&turned, Processor::NemoChonk, Budget::default()).unwrap();
        let grid = prepared.grid;
        assert_eq!((grid.height, grid.width, grid.tokens()), (4, 2, 3));
        let breaks: Vec<u32> = (0..grid.tokens()).filter(|&at| grid.is_break(at)).collect();
        assert_eq!(breaks, [1]);
        assert_eq!(
            prepared.pixels.len(),
            Processor::NemoChonk.pixel_bytes(grid)
        );
        assert!(!grid_of(&turned).is_break(1));
    }

    /// The grid of a file's header, in tokens.
    fn grid_of(file: &[u8]) -> Grid {
        Picture::open(file, Processor::Glimmer, Budget::default())
            .unwrap()
            .grid()
    }

    #[test]
    fn a_png_is_turned_by_its_exif_or_else_its_xmp() {
        let row = [0; 56];
        let tall = Grid {
            height: 4,
            width: 2,
            breaks: false,
        };
        let exif = png_row(56, 8, 0, &row, &[(b"eXIf", TURNED)]);
        assert_eq!(grid_of(&exif), tall);
        let text = [b"XML:com.adobe.xmp\0".as_slice(), XMP].concat();
        let xmp = png_row(56, 8, 0, &row, &[(b"tEXt", &text)]);
        assert_eq!(grid_of(&xmp), tall);
        let prepared = prepare(&exif, Processor::Glimmer, Budget::default()).unwrap();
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
            breaks: false,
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
            Picture::open(&file, Processor::Glimmer, Budget::default()).err()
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
