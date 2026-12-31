//! A PNG as Pillow 13.0.0 reads it: what it refuses, where it finds an
//! orientation, and which rows its image data holds. ImageIO then decodes a
//! file rebuilt from the critical chunks alone, so no colour profile or
//! animation reaches it, and its transparency is told apart.
//!
//! Upstream takes a picture whose image data is corrupt: the rows before the
//! fault, the rest zero, and its orientation not applied. So does this.

use crate::imageio::Opacity;
use crate::orientation::{self, Exif, Xmp};
use crate::picture::over_white;
use crate::zlib::{self, Filled, Inflater};

pub(crate) const SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
/// The most bytes one compressed text may hold once inflated.
const MAX_TEXT: usize = 1 << 20;
/// The most bytes the texts of a file may hold in all, once inflated.
const MAX_TEXTS: usize = 64 << 20;
/// The seven passes of an interlaced file: first column and row, then steps.
const ADAM7: [(usize, usize, usize, usize); 7] = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
];

/// What the file is refused for; upstream says the same of each.
pub(crate) struct Refused;

/// How the rows of the image data end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    /// Every row is there, and the stream ends after the last one as it should.
    Complete,
    /// Every row is there, and the stream does not end well or does not end.
    Loose,
    /// The stream ends, as it should, with rows to come.
    Early,
    /// The stream is corrupt, or names a filter there is not.
    Corrupt,
}

#[derive(Clone, Copy, Default)]
struct Header {
    width: u32,
    height: u32,
    depth: u8,
    colour: u8,
    interlaced: bool,
}

impl Header {
    fn read(data: &[u8]) -> Result<Self, Refused> {
        let &[
            w0,
            w1,
            w2,
            w3,
            h0,
            h1,
            h2,
            h3,
            depth,
            colour,
            _,
            filter,
            interlace,
            ..,
        ] = data
        else {
            return Err(Refused);
        };
        let known = matches!(
            (colour, depth),
            (0, 1 | 2 | 4 | 8 | 16) | (3, 1 | 2 | 4 | 8) | (2 | 4 | 6, 8 | 16)
        );
        if !known || filter != 0 {
            return Err(Refused);
        }
        Ok(Self {
            width: u32::from_be_bytes([w0, w1, w2, w3]),
            height: u32::from_be_bytes([h0, h1, h2, h3]),
            depth,
            colour,
            interlaced: interlace != 0,
        })
    }

    fn bits_per_pixel(&self) -> usize {
        let channels = match self.colour {
            2 => 3,
            4 => 2,
            6 => 4,
            _ => 1,
        };
        channels * usize::from(self.depth)
    }
}

/// A text Pillow keeps under a keyword, and whether it keeps it as bytes.
struct Text {
    value: Vec<u8>,
    bytes: bool,
}

/// What the chunks say of the picture besides its pixels.
#[derive(Default)]
struct Notes {
    exif: Option<Text>,
    raw_profile: Option<Text>,
    xmp_key: Option<Text>,
    xmp: Option<Text>,
    /// The bytes of the texts so far.
    texts: usize,
    transparency: Option<Vec<u8>>,
    frames: bool,
    sequence: Option<u32>,
}

impl Notes {
    fn keep(&mut self, keyword: &[u8], value: Vec<u8>, bytes: bool) {
        let slot = match keyword {
            b"exif" => &mut self.exif,
            b"Raw profile type exif" => &mut self.raw_profile,
            b"XML:com.adobe.xmp" => &mut self.xmp_key,
            b"xmp" => &mut self.xmp,
            _ => return,
        };
        *slot = Some(Text { value, bytes });
    }

    /// Counts inflated bytes, so that many small chunks cannot ask for much work.
    fn spend(&mut self, bytes: usize) -> Result<(), Refused> {
        self.texts += bytes;
        (self.texts <= MAX_TEXTS).then_some(()).ok_or(Refused)
    }

    /// The inflated text of a compressed field, `None` if it is corrupt.
    fn inflate(&mut self, field: &[u8]) -> Result<Option<Vec<u8>>, Refused> {
        let mut inflater = Inflater::new(field).ok_or(Refused)?;
        let mut text = Vec::new();
        let mut part = [0; 4096];
        loop {
            let (made, more) = match inflater.fill(&mut part) {
                Filled::Full => (part.len(), true),
                Filled::Short(made) => (made, false),
                Filled::Broken => return Ok(None),
            };
            text.extend_from_slice(&part[..made]);
            self.spend(made)?;
            if text.len() > MAX_TEXT {
                return Err(Refused);
            }
            if !more {
                return Ok(Some(text));
            }
        }
    }

    /// Reads one chunk, refusing what Pillow's handler of it raises on.
    fn read(&mut self, kind: &[u8], data: &[u8], header: &Header) -> Result<(), Refused> {
        let least = |len: usize| (data.len() >= len).then_some(()).ok_or(Refused);
        match kind {
            b"gAMA" => least(4)?,
            b"cHRM" => least(32)?,
            b"sRGB" => least(1)?,
            b"pHYs" => least(9)?,
            b"tRNS" if header.depth > 0 && matches!(header.colour, 0 | 2 | 3) => {
                least([2, 0, 6, 0][usize::from(header.colour)])?;
                self.transparency = Some(data.to_vec());
            }
            b"eXIf" => self.keep(b"exif", data.to_vec(), true),
            b"iCCP" => {
                let end = data.iter().position(|&b| b == 0);
                let method = end.map_or(0, |at| at + 1);
                if data.get(method) != Some(&0) {
                    return Err(Refused);
                }
                self.inflate(&data[method + 1..])?;
            }
            b"tEXt" => {
                let (keyword, value) = split_at_zero(data).unwrap_or((data, &[]));
                self.spend(value.len())?;
                self.keep(keyword, value.to_vec(), keyword == b"exif");
            }
            b"zTXt" => {
                let (keyword, value) = split_at_zero(data).unwrap_or((data, &[]));
                if value.first().is_some_and(|&method| method != 0) {
                    return Err(Refused);
                }
                let text = self.inflate(value.get(1..).unwrap_or_default())?;
                self.keep(keyword, text.unwrap_or_default(), false);
            }
            b"iTXt" => self.international(data)?,
            b"acTL" => {
                least(8)?;
                let frames = u32_at(data, 0);
                self.frames = !self.frames && (1..=0x8000_0000).contains(&frames);
            }
            b"fcTL" => {
                least(26)?;
                let sequence = u32_at(data, 0);
                let follows = match self.sequence {
                    None => sequence == 0,
                    Some(last) => sequence.checked_sub(1) == Some(last),
                };
                let inside = |at: usize, of: u32| {
                    u64::from(u32_at(data, at)) + u64::from(u32_at(data, at + 8)) <= u64::from(of)
                };
                if !follows || !inside(4, header.width) || !inside(8, header.height) {
                    return Err(Refused);
                }
                self.sequence = Some(sequence);
            }
            _ => {}
        }
        Ok(())
    }

    fn international(&mut self, data: &[u8]) -> Result<(), Refused> {
        let Some((keyword, rest)) = split_at_zero(data) else {
            return Ok(());
        };
        let &[compressed, method, ref rest @ ..] = rest else {
            return Ok(());
        };
        let Some((language, rest)) = split_at_zero(rest) else {
            return Ok(());
        };
        let Some((translated, value)) = split_at_zero(rest) else {
            return Ok(());
        };
        let value = match (compressed, method) {
            (0, _) => {
                self.spend(value.len())?;
                value.to_vec()
            }
            (_, 0) => match self.inflate(value)? {
                Some(text) => text,
                None => return Ok(()),
            },
            _ => return Ok(()),
        };
        if keyword == b"XML:com.adobe.xmp" {
            self.keep(b"xmp", value.clone(), true);
        }
        let texts = [language, translated, &value];
        if texts.iter().all(|text| std::str::from_utf8(text).is_ok()) {
            self.keep(keyword, value, false);
        }
        Ok(())
    }

    fn orientation(&self) -> u8 {
        let profile;
        let exif = match (&self.exif, &self.raw_profile) {
            (Some(text), _) if text.bytes => Exif::Block(&text.value),
            (Some(_), _) => Exif::Unreadable,
            (None, Some(text)) => match from_profile(&text.value) {
                Some(block) => {
                    profile = block;
                    Exif::Block(&profile)
                }
                None => Exif::Unreadable,
            },
            (None, None) => Exif::None,
        };
        let filled = |text: &&Text| !text.value.is_empty();
        let xmp = match (
            self.xmp_key.as_ref().filter(filled),
            self.xmp.as_ref().filter(filled),
        ) {
            (Some(text), _) => Xmp::Packet(&text.value),
            (None, Some(text)) if text.bytes => Xmp::Packet(&text.value),
            (None, Some(_)) => Xmp::Unsearchable,
            (None, None) => Xmp::None,
        };
        orientation::orientation(exif, xmp)
    }
}

/// The bytes of a "Raw profile type exif" text: hex digits from its fourth line.
fn from_profile(text: &[u8]) -> Option<Vec<u8>> {
    let mut digits = Vec::new();
    let mut high = None;
    for line in text.split(|&b| b == b'\n').skip(3) {
        for &character in line {
            if character.is_ascii_whitespace() || character == 0x0b {
                // Whitespace may part two bytes, not the digits of one.
                if high.is_some() {
                    return None;
                }
                continue;
            }
            let digit = char::from(character).to_digit(16)? as u8;
            match high.take() {
                None => high = Some(digit),
                Some(first) => digits.push(first << 4 | digit),
            }
        }
    }
    high.is_none().then_some(digits)
}

fn split_at_zero(data: &[u8]) -> Option<(&[u8], &[u8])> {
    let at = data.iter().position(|&b| b == 0)?;
    Some((&data[..at], &data[at + 1..]))
}

/// The big-endian number at `at`, which the caller has checked to be there.
fn u32_at(data: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
}

/// A chunk of a file: its kind and its data, `cut` if the file ends inside it.
struct Chunk<'a> {
    kind: &'a [u8],
    data: &'a [u8],
    cut: bool,
    /// The checksum, if the file holds it.
    checksum: Option<u32>,
    next: usize,
}

/// The chunk at `at`; `None` where the file ends or holds no chunk.
fn chunk(file: &[u8], at: usize) -> Option<Chunk<'_>> {
    let head = file.get(at..at.checked_add(8)?)?;
    let kind = &head[4..];
    if !kind.iter().all(|&b| b.is_ascii_alphanumeric() || b == b'_') {
        return None;
    }
    let length = u32_at(head, 0) as usize;
    let start = at + 8;
    let end = start.checked_add(length)?;
    let data = &file[start..end.min(file.len())];
    let checksum = file
        .get(end..end.saturating_add(4))
        .map(|bytes| u32_at(bytes, 0));
    Some(Chunk {
        kind,
        data,
        cut: end > file.len(),
        checksum,
        next: end.saturating_add(4),
    })
}

pub(crate) struct Png<'a> {
    header: Header,
    palette: &'a [u8],
    /// The data of the image chunks, which may be cut.
    data: Vec<&'a [u8]>,
    notes: Notes,
    /// Whether a chunk after the image data is one Pillow raises on, which
    /// leaves the picture as stored.
    broken_after: bool,
}

impl<'a> Png<'a> {
    pub(crate) fn parse(file: &'a [u8]) -> Result<Self, Refused> {
        let mut header = None;
        let mut palette: &[u8] = &[];
        let mut notes = Notes::default();
        let mut at = SIGNATURE.len();
        loop {
            let found = chunk(file, at).ok_or(Refused)?;
            match found.kind {
                b"IDAT" => break,
                b"IEND" | b"fdAT" => return Err(Refused),
                _ => {}
            }
            if found.cut || found.checksum != Some(zlib::crc32(&[found.kind, found.data])) {
                return Err(Refused);
            }
            match found.kind {
                b"IHDR" if header.is_none() => header = Some(Header::read(found.data)?),
                b"IHDR" => return Err(Refused),
                b"PLTE" => palette = found.data,
                // A first frame smaller than the image is not taken.
                b"fcTL" => {
                    let header = header.ok_or(Refused)?;
                    notes.read(found.kind, found.data, &header)?;
                    if u32_at(found.data, 4) != header.width
                        || u32_at(found.data, 8) != header.height
                    {
                        return Err(Refused);
                    }
                }
                kind => notes.read(kind, found.data, &header.unwrap_or_default())?,
            }
            at = found.next;
        }
        let header = header.ok_or(Refused)?;
        if header.width == 0 || header.height == 0 || (header.colour == 3 && palette.is_empty()) {
            return Err(Refused);
        }
        let mut png = Self {
            header,
            palette,
            data: Vec::new(),
            notes,
            broken_after: false,
        };
        png.read_on(file, at);
        Ok(png)
    }

    /// Gathers the image data from `at` and reads the chunks after it.
    fn read_on(&mut self, file: &'a [u8], mut at: usize) {
        while let Some(found) = chunk(file, at).filter(|c| matches!(c.kind, b"IDAT" | b"DDAT")) {
            self.broken_after |= found.cut && !self.data.is_empty();
            self.data.push(found.data);
            at = found.next;
        }
        while let Some(found) = chunk(file, at) {
            match found.kind {
                b"IEND" => break,
                b"fcTL" if self.notes.frames => break,
                _ => {}
            }
            let read = if found.cut || found.kind == b"fdAT" {
                Err(Refused)
            } else {
                self.notes.read(found.kind, found.data, &self.header)
            };
            if read.is_err() {
                self.broken_after = true;
                break;
            }
            at = found.next;
        }
    }

    pub(crate) fn size(&self) -> (u32, u32) {
        (self.header.width, self.header.height)
    }

    pub(crate) fn orientation(&self) -> u8 {
        if self.broken_after {
            1
        } else {
            self.notes.orientation()
        }
    }

    /// How much of each pixel shows, as Pillow has it, besides what the palette
    /// says: of a key only the low bytes count, and they are compared to the 8
    /// bits a sample becomes.
    pub(crate) fn opacity(&self) -> Opacity {
        let Some(chunk) = &self.notes.transparency else {
            return Opacity::Stored;
        };
        match (self.header.colour, self.header.depth) {
            (0, 1) => Opacity::Keyed([u8::from(chunk[..2] != [0, 0]) * 255; 3]),
            (0, _) => Opacity::Keyed([chunk[1]; 3]),
            (2, _) => Opacity::Keyed([chunk[1], chunk[3], chunk[5]]),
            _ => Opacity::Full,
        }
    }

    /// Whether the image data is corrupt, which leaves the picture as stored.
    pub(crate) fn corrupt(&self) -> bool {
        matches!(self.rows(&self.data.concat(), |_| {}), Ok(End::Corrupt))
    }

    /// The file ImageIO decodes, its palette over white if `white`, and whether
    /// the image data is corrupt. The caller has bounded the number of pixels.
    pub(crate) fn rebuilt(&self, white: bool) -> Result<(Vec<u8>, bool), Refused> {
        let mut data = self.data.concat();
        let end = self.rows(&data, |_| {})?;
        // ImageIO reads only a stream that is whole: give it one.
        if end != End::Complete {
            let mut rows = Vec::new();
            self.rows(&data, |row| rows.extend_from_slice(row))?;
            data = zlib::compress(&rows).ok_or(Refused)?;
        }
        let header = &self.header;
        let mut file = SIGNATURE.to_vec();
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend(header.width.to_be_bytes());
        ihdr.extend(header.height.to_be_bytes());
        ihdr.extend([
            header.depth,
            header.colour,
            0,
            0,
            u8::from(header.interlaced),
        ]);
        push_chunk(&mut file, b"IHDR", &ihdr);
        if header.colour == 3 {
            // Every index has a colour: black where the file gives none.
            let mut palette = self.palette.to_vec();
            palette.resize(3 << header.depth, 0);
            if let Some(alphas) = self.notes.transparency.as_ref().filter(|_| white) {
                for (colour, &alpha) in palette.as_chunks_mut::<3>().0.iter_mut().zip(alphas) {
                    *colour = over_white(*colour, alpha);
                }
            }
            push_chunk(&mut file, b"PLTE", &palette);
        }
        push_chunk(&mut file, b"IDAT", &data);
        push_chunk(&mut file, b"IEND", &[]);
        Ok((file, end == End::Corrupt))
    }

    /// Inflates row by row, as far as the last row and no further, and gives
    /// `take` each row with its filter byte: zeros for a row that does not
    /// come. Data that just stops is refused.
    fn rows(&self, data: &[u8], mut take: impl FnMut(&[u8])) -> Result<End, Refused> {
        let mut inflater = Inflater::new(data).ok_or(Refused)?;
        let mut row = Vec::new();
        let mut end = End::Complete;
        for (bytes, rows) in self.passes()? {
            row.resize(1 + bytes, 0);
            for _ in 0..rows {
                if end == End::Complete && inflater.ended() {
                    end = End::Early;
                }
                if end == End::Complete {
                    match inflater.fill(&mut row) {
                        Filled::Full if row[0] <= 4 => {}
                        Filled::Full | Filled::Broken => end = End::Corrupt,
                        Filled::Short(_) => return Err(Refused),
                    }
                }
                if end != End::Complete {
                    row.fill(0);
                }
                take(&row);
            }
        }
        if end == End::Complete && !ends_here(&mut inflater) {
            end = End::Loose;
        }
        Ok(end)
    }

    /// The bytes of a row and the number of rows of each pass that has any.
    fn passes(&self) -> Result<Vec<(usize, usize)>, Refused> {
        let (width, height) = (self.header.width as usize, self.header.height as usize);
        let passes: &[_] = if self.header.interlaced {
            &ADAM7
        } else {
            &[(0, 0, 1, 1)]
        };
        let mut sizes = Vec::new();
        for &(x, y, across, down) in passes {
            let columns = width.saturating_sub(x).div_ceil(across);
            let rows = height.saturating_sub(y).div_ceil(down);
            if columns == 0 || rows == 0 {
                continue;
            }
            let bits = columns
                .checked_mul(self.header.bits_per_pixel())
                .ok_or(Refused)?;
            sizes.push((bits.div_ceil(8), rows));
        }
        Ok(sizes)
    }
}

/// Whether the stream ends, checksum and all, with nothing more in it.
fn ends_here(inflater: &mut Inflater<'_>) -> bool {
    inflater.ended() || (inflater.fill(&mut [0]) == Filled::Short(0) && inflater.ended())
}

pub(crate) fn push_chunk(file: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    file.extend((data.len() as u32).to_be_bytes());
    file.extend(kind);
    file.extend(data);
    file.extend(zlib::crc32(&[kind, data]).to_be_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grey PNG of 4 by 3 pixels around the image data.
    fn file(data: &[u8]) -> Vec<u8> {
        let mut file = SIGNATURE.to_vec();
        push_chunk(&mut file, b"IHDR", &[0, 0, 0, 4, 0, 0, 0, 3, 8, 0, 0, 0, 0]);
        push_chunk(&mut file, b"IDAT", data);
        push_chunk(&mut file, b"IEND", &[]);
        file
    }

    /// How the rows of that file end, and their bytes.
    fn rows(data: &[u8]) -> Option<(End, Vec<u8>)> {
        let file = file(data);
        let png = Png::parse(&file).ok()?;
        let mut rows = Vec::new();
        let end = png.rows(data, |row| rows.extend_from_slice(row)).ok()?;
        Some((end, rows))
    }

    fn compressed(filters: &[u8]) -> Vec<u8> {
        let rows: Vec<u8> = filters.iter().flat_map(|&f| [f, 7, 7, 7, 7]).collect();
        zlib::compress(&rows).unwrap()
    }

    const ROW: [u8; 5] = [0, 7, 7, 7, 7];
    const NONE: [u8; 5] = [0; 5];

    #[test]
    fn a_stream_that_ends_early_leaves_the_other_rows_zero() {
        let (end, rows) = rows(&compressed(&[0, 0])).unwrap();
        assert_eq!(end, End::Early);
        assert_eq!(rows, [ROW, ROW, NONE].concat());
    }

    #[test]
    fn an_unknown_filter_ends_the_picture_at_its_row() {
        let (end, rows) = rows(&compressed(&[0, 5, 0])).unwrap();
        assert_eq!(end, End::Corrupt);
        assert_eq!(rows, [ROW, NONE, NONE].concat());
    }

    #[test]
    fn a_stream_that_does_not_end_well_is_told() {
        let whole = compressed(&[0, 0, 0]);
        let cut = &whole[..whole.len() - 4];
        assert_eq!(rows(cut).unwrap().0, End::Loose);
        assert_eq!(rows(&compressed(&[0, 0, 0, 0])).unwrap().0, End::Loose);
    }

    #[test]
    fn data_that_just_stops_is_refused() {
        let whole = compressed(&[0, 0, 0]);
        assert!(rows(&whole[..4]).is_none());
        assert!(rows(&[]).is_none());
        assert_eq!(rows(&whole).unwrap().0, End::Complete);
    }
}
