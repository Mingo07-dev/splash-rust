//! A WebP file taken apart: libwebp, under ImageIO, gets a still file of the
//! first frame's image chunks alone, and an animation's canvas is filled with
//! black around that frame, as Pillow 13.0.0 gives it, transparent if the file
//! says it has alpha.

use crate::orientation::{self, Exif, Xmp};

/// What the file is refused for; upstream says the same of each.
pub(crate) struct Refused;

const ANIMATION: u8 = 0x02;
const HAS_XMP: u8 = 0x04;
const HAS_EXIF: u8 = 0x08;
const HAS_ALPHA: u8 = 0x10;

/// Whether the file starts as a WebP that Pillow opens.
pub(crate) fn is_webp(file: &[u8]) -> bool {
    file.len() >= 16
        && file.starts_with(b"RIFF")
        && &file[8..12] == b"WEBP"
        && matches!(&file[12..16], b"VP8 " | b"VP8L" | b"VP8X")
}

fn u24(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], 0])
}

/// A chunk's kind, its data and what follows it.
type Chunk<'a> = ([u8; 4], &'a [u8], &'a [u8]);

/// The chunk at the start of `bytes`.
fn chunk(bytes: &[u8]) -> Result<Chunk<'_>, Refused> {
    let &[a, b, c, d, s0, s1, s2, s3, ref rest @ ..] = bytes else {
        return Err(Refused);
    };
    let size = u32::from_le_bytes([s0, s1, s2, s3]) as usize;
    let data = rest.get(..size).ok_or(Refused)?;
    let padded = size.saturating_add(size & 1).min(rest.len());
    Ok(([a, b, c, d], data, &rest[padded..]))
}

/// The width and height the bitstream of a `VP8 ` or `VP8L` chunk declares.
fn bitstream_size(kind: &[u8; 4], data: &[u8]) -> Result<(u32, u32), Refused> {
    match (kind, data) {
        (b"VP8 ", &[_, _, _, 0x9d, 0x01, 0x2a, w0, w1, h0, h1, ..]) => {
            let side = |low, high| u32::from(u16::from_le_bytes([low, high]) & 0x3fff);
            Ok((side(w0, w1), side(h0, h1)))
        }
        (b"VP8L", &[0x2f, a, b, c, d, ..]) => {
            let bits = u32::from_le_bytes([a, b, c, d]);
            Ok(((bits & 0x3fff) + 1, (bits >> 14 & 0x3fff) + 1))
        }
        _ => Err(Refused),
    }
}

/// The image chunks of one frame.
#[derive(Default)]
struct Image<'a> {
    alpha: Option<&'a [u8]>,
    bitstream: Option<([u8; 4], &'a [u8])>,
}

impl<'a> Image<'a> {
    fn take(&mut self, kind: [u8; 4], data: &'a [u8]) {
        match &kind {
            b"ALPH" => self.alpha = self.alpha.or(Some(data)),
            b"VP8 " | b"VP8L" => self.bitstream = self.bitstream.or(Some((kind, data))),
            _ => {}
        }
    }
}

pub(crate) struct Webp<'a> {
    canvas: (u32, u32),
    /// Left, top, width and height of the first frame.
    frame: (u32, u32, u32, u32),
    /// Whether an alpha the frame may store counts.
    has_alpha: bool,
    image: Image<'a>,
    exif: Option<&'a [u8]>,
    xmp: Option<&'a [u8]>,
}

impl<'a> Webp<'a> {
    /// `file` must pass [`is_webp`].
    pub(crate) fn parse(file: &'a [u8]) -> Result<Self, Refused> {
        let riff = u32::from_le_bytes([file[4], file[5], file[6], file[7]]) as usize;
        // The whole of the RIFF must be there; what follows it is not read.
        let body = riff
            .checked_add(8)
            .and_then(|end| file.get(12..end))
            .ok_or(Refused)?;
        let (kind, data, mut rest) = chunk(body)?;
        let mut image = Image::default();
        if &kind != b"VP8X" {
            let size = bitstream_size(&kind, data)?;
            image.take(kind, data);
            return Ok(Self {
                canvas: size,
                frame: (0, 0, size.0, size.1),
                has_alpha: true,
                image,
                exif: None,
                xmp: None,
            });
        }
        if data.len() < 10 {
            return Err(Refused);
        }
        let flags = data[0];
        let canvas = (u24(&data[4..]) + 1, u24(&data[7..]) + 1);
        let animated = flags & ANIMATION != 0;
        let mut frame = None;
        let (mut exif, mut xmp) = (None, None);
        while !rest.is_empty() {
            let (kind, data, after) = chunk(rest)?;
            rest = after;
            match &kind {
                b"EXIF" if flags & HAS_EXIF != 0 => exif = exif.or(Some(data)),
                b"XMP " if flags & HAS_XMP != 0 => xmp = xmp.or(Some(data)),
                b"ANMF" if animated && frame.is_none() => {
                    frame = Some(first_frame(data, &mut image)?);
                }
                _ if !animated => image.take(kind, data),
                _ => {}
            }
        }
        let (kind, data) = image.bitstream.ok_or(Refused)?;
        let size = bitstream_size(&kind, data)?;
        let frame = frame.unwrap_or((0, 0, canvas.0, canvas.1));
        let (x, y, width, height) = frame;
        if (width, height) != size || x + width > canvas.0 || y + height > canvas.1 {
            return Err(Refused);
        }
        Ok(Self {
            canvas,
            frame,
            has_alpha: !animated || flags & HAS_ALPHA != 0,
            image,
            exif,
            xmp,
        })
    }

    pub(crate) fn size(&self) -> (u32, u32) {
        self.canvas
    }

    /// Left, top, width and height of the first frame on the canvas.
    pub(crate) fn frame(&self) -> (u32, u32, u32, u32) {
        self.frame
    }

    /// Whether what the frame says is transparent is; a canvas around it is too.
    pub(crate) fn has_alpha(&self) -> bool {
        self.has_alpha
    }

    pub(crate) fn orientation(&self) -> u8 {
        orientation::orientation(
            self.exif.map_or(Exif::None, Exif::Block),
            self.xmp.map_or(Xmp::None, Xmp::Packet),
        )
    }

    /// The still file of the first frame.
    pub(crate) fn rebuilt(&self) -> Result<Vec<u8>, Refused> {
        let (kind, data) = self.image.bitstream.ok_or(Refused)?;
        let mut chunks = b"WEBP".to_vec();
        // Lossless data holds its own alpha; lossy alpha is a chunk of its own.
        if let Some(alpha) = self.image.alpha.filter(|_| &kind == b"VP8 ") {
            let (_, _, width, height) = self.frame;
            let mut header = vec![HAS_ALPHA, 0, 0, 0];
            header.extend(&(width - 1).to_le_bytes()[..3]);
            header.extend(&(height - 1).to_le_bytes()[..3]);
            push_chunk(&mut chunks, b"VP8X", &header);
            push_chunk(&mut chunks, b"ALPH", alpha);
        }
        push_chunk(&mut chunks, &kind, data);
        let mut file = b"RIFF".to_vec();
        file.extend((chunks.len() as u32).to_le_bytes());
        file.extend(chunks);
        Ok(file)
    }
}

/// The place of an `ANMF` chunk's frame, whose image chunks go into `image`.
fn first_frame<'a>(data: &'a [u8], image: &mut Image<'a>) -> Result<(u32, u32, u32, u32), Refused> {
    if data.len() < 16 {
        return Err(Refused);
    }
    let mut rest = &data[16..];
    while !rest.is_empty() {
        let (kind, data, after) = chunk(rest)?;
        rest = after;
        image.take(kind, data);
    }
    Ok((
        u24(data) * 2,
        u24(&data[3..]) * 2,
        u24(&data[6..]) + 1,
        u24(&data[9..]) + 1,
    ))
}

fn push_chunk(file: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    file.extend(kind);
    file.extend((data.len() as u32).to_le_bytes());
    file.extend(data);
    if data.len() % 2 == 1 {
        file.push(0);
    }
}
