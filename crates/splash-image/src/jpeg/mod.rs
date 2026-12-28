//! A JPEG, baseline or progressive, grey or in YCbCr at 4:4:4, 4:2:2 or 4:2:0,
//! decoded to the bytes libjpeg gives Pillow by default. What libjpeg would
//! decode with a warning, making up what is missing, is refused, and so is any
//! other kind of JPEG. The algorithms are libjpeg's (see THIRD_PARTY_NOTICES.md).

mod colour;
mod huffman;
mod idct;
mod scan;

use crate::orientation::{self, Exif, Xmp};
use crate::picture::Rgb;
use colour::Plane;
use huffman::{Bits, Table};
use scan::{Band, Block, State, Tables, ZIGZAG};

/// The most scans a file may have.
const MAX_SCANS: u32 = 100;
const XMP_PREFIX: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";

/// What the file is refused for; upstream says the same of each.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Refused;

/// The scans a JPEG's decoder reads, counted as upstream does before anything
/// parses the file: its start-of-scan markers before its end, stepping over
/// each segment by its length.
fn count_scans(file: &[u8]) -> u32 {
    let mut scans = 0;
    let mut at = 2;
    while let Some(found) = file.get(at..).and_then(|rest| {
        rest.windows(2)
            .position(|pair| pair[0] == 0xff && matches!(pair[1], 0xc0..=0xcf | 0xd9..=0xfe))
    }) {
        let code_at = at + found + 1;
        match file[code_at] {
            0xd9 => break,
            0xda => scans += 1,
            _ => {}
        }
        let length = &file[code_at + 1..(code_at + 3).min(file.len())];
        let length = length.iter().fold(0, |n, &b| n << 8 | usize::from(b));
        at = code_at + 1 + length;
    }
    scans
}

#[derive(Clone, Copy, Default)]
struct Component {
    id: u8,
    /// Blocks an MCU holds across and down.
    across: usize,
    down: usize,
    table: usize,
}

#[derive(Clone, Default)]
struct Frame {
    width: usize,
    height: usize,
    components: Vec<Component>,
    /// Sequential or progressive with Huffman codes and 8-bit samples.
    kind: u8,
}

#[derive(Clone)]
pub(crate) struct Jpeg<'a> {
    file: &'a [u8],
    frame: Frame,
    frames: u32,
    quantization: [Option<[u16; 64]>; 4],
    dc: [Option<Table>; 4],
    ac: [Option<Table>; 4],
    restart_interval: usize,
    exif: Vec<u8>,
    xmp: Option<&'a [u8]>,
    jfif: bool,
    /// The colour transform an Adobe marker names.
    adobe: Option<u8>,
    /// Where the first scan's segment begins.
    first_scan: usize,
}

/// The next marker from `at`: its code and where what follows it begins.
/// Anything before it is passed over, as libjpeg does.
fn next_marker(file: &[u8], mut at: usize) -> Option<(u8, usize)> {
    loop {
        at += file.get(at..)?.iter().position(|&b| b == 0xff)?;
        while file.get(at) == Some(&0xff) {
            at += 1;
        }
        let &code = file.get(at)?;
        at += 1;
        if code != 0 {
            return Some((code, at));
        }
    }
}

/// The data of the segment at `at` and where it ends.
fn segment(file: &[u8], at: usize) -> Result<(&[u8], usize), Refused> {
    let length = file.get(at..at + 2).ok_or(Refused)?;
    let length = usize::from(u16::from_be_bytes([length[0], length[1]]));
    let end = at + length.max(2);
    Ok((file.get(at + 2..end).ok_or(Refused)?, end))
}

impl<'a> Jpeg<'a> {
    /// Reads the headers, up to the first scan.
    pub(crate) fn parse(file: &'a [u8]) -> Result<Self, Refused> {
        if count_scans(file) > MAX_SCANS || !file.starts_with(&[0xff, 0xd8, 0xff]) {
            return Err(Refused);
        }
        let mut jpeg = Self {
            file,
            frame: Frame::default(),
            frames: 0,
            quantization: [None; 4],
            dc: Default::default(),
            ac: Default::default(),
            restart_interval: 0,
            exif: Vec::new(),
            xmp: None,
            jfif: false,
            adobe: None,
            first_scan: 0,
        };
        let mut at = 2;
        loop {
            let (code, after) = next_marker(file, at).ok_or(Refused)?;
            // Pillow knows no marker below 0xC0, and libjpeg takes no second
            // start of an image, nor its end before a scan.
            if code < 0xc0 || matches!(code, 0xd8 | 0xd9) {
                return Err(Refused);
            }
            if code == 0xda {
                break;
            }
            at = jpeg.read(code, after)?;
        }
        jpeg.first_scan = at;
        (jpeg.frames > 0).then_some(jpeg).ok_or(Refused)
    }

    /// Reads the marker `code` whose segment, if it has one, begins at `at`,
    /// and returns where it ends.
    fn read(&mut self, code: u8, at: usize) -> Result<usize, Refused> {
        match code {
            // Markers that stand alone.
            0x01 | 0xd0..=0xd9 => return Ok(at),
            // Those libjpeg does not take.
            0xc8 | 0xf0..=0xfd => return Err(Refused),
            _ => {}
        }
        let file = self.file;
        let (data, end) = segment(file, at)?;
        match code {
            0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf | 0xde => {
                self.read_frame(code, data)?
            }
            0xc4 => self.read_huffman(data)?,
            0xdb => self.read_quantization(data)?,
            0xdd => {
                let &[high, low] = data else {
                    return Err(Refused);
                };
                self.restart_interval = usize::from(u16::from_be_bytes([high, low]));
            }
            0xe0 => self.jfif |= data.len() >= 14 && data.starts_with(b"JFIF\0"),
            0xe1 if data.starts_with(b"Exif\0\0") => {
                let skipped = if self.exif.is_empty() { 0 } else { 6 };
                self.exif.extend_from_slice(&data[skipped..]);
            }
            0xe1 if data.starts_with(XMP_PREFIX) => self.xmp = Some(&data[XMP_PREFIX.len()..]),
            0xee if data.len() >= 12 && data.starts_with(b"Adobe") => self.adobe = Some(data[11]),
            _ => {}
        }
        Ok(end)
    }

    fn read_frame(&mut self, code: u8, data: &[u8]) -> Result<(), Refused> {
        let &[precision, h0, h1, w0, w1, count, ref rest @ ..] = data else {
            return Err(Refused);
        };
        let count = usize::from(count);
        if precision != 8 || !matches!(count, 1 | 3 | 4) || rest.len() < 3 * count {
            return Err(Refused);
        }
        let components = rest.as_chunks::<3>().0[..count]
            .iter()
            .map(|&[id, sampling, table]| Component {
                id,
                across: usize::from(sampling >> 4),
                down: usize::from(sampling & 15),
                table: usize::from(table),
            })
            .collect();
        self.frames += 1;
        self.frame = Frame {
            width: usize::from(u16::from_be_bytes([w0, w1])),
            height: usize::from(u16::from_be_bytes([h0, h1])),
            components,
            kind: code,
        };
        Ok(())
    }

    fn read_huffman(&mut self, mut data: &[u8]) -> Result<(), Refused> {
        while !data.is_empty() {
            let (head, rest) = data.split_at_checked(17).ok_or(Refused)?;
            let count = head[1..].iter().map(|&n| usize::from(n)).sum();
            let (symbols, rest) = rest.split_at_checked(count).ok_or(Refused)?;
            let tables = match head[0] >> 4 {
                0 => &mut self.dc,
                1 => &mut self.ac,
                _ => return Err(Refused),
            };
            let slot = tables.get_mut(usize::from(head[0] & 15)).ok_or(Refused)?;
            *slot = Some(Table::new(&head[1..], symbols)?);
            data = rest;
        }
        Ok(())
    }

    fn read_quantization(&mut self, mut data: &[u8]) -> Result<(), Refused> {
        while let Some((&head, rest)) = data.split_first() {
            let wide = head >> 4 != 0;
            let (values, rest) = rest
                .split_at_checked(if wide { 128 } else { 64 })
                .ok_or(Refused)?;
            let mut table = [0; 64];
            for (k, &place) in ZIGZAG.iter().enumerate() {
                table[place] = if wide {
                    u16::from_be_bytes([values[2 * k], values[2 * k + 1]])
                } else {
                    u16::from(values[k])
                };
            }
            *self
                .quantization
                .get_mut(usize::from(head & 15))
                .ok_or(Refused)? = Some(table);
            data = rest;
        }
        Ok(())
    }

    /// Width and height.
    pub(crate) fn size(&self) -> (u32, u32) {
        (self.frame.width as u32, self.frame.height as u32)
    }

    pub(crate) fn orientation(&self) -> u8 {
        let exif = if self.exif.is_empty() {
            Exif::None
        } else {
            Exif::Block(&self.exif)
        };
        orientation::orientation(exif, self.xmp.map_or(Xmp::None, Xmp::Packet))
    }

    /// The pixels in RGB. The caller has bounded their number.
    pub(crate) fn decode(&self) -> Result<Rgb, Refused> {
        // Tables may change from a scan to the next.
        let mut jpeg = self.clone();
        let mut decoder = Decoder::new(&jpeg)?;
        let (mut at, mut scans) = (jpeg.first_scan, 0);
        loop {
            // A file without its end is refused.
            let (code, after) = next_marker(jpeg.file, at).ok_or(Refused)?;
            match code {
                0xd9 => break,
                // Counted here too: `count_scans` passes over bytes that it
                // takes for a segment's.
                0xda if scans < MAX_SCANS => {
                    at = decoder.scan(&jpeg, after)?;
                    scans += 1;
                }
                // Only what may stand between two scans.
                0xc4 | 0xdb | 0xdd | 0xdc | 0xe0..=0xef | 0xfe => at = jpeg.read(code, after)?,
                _ => return Err(Refused),
            }
        }
        decoder.finish((jpeg.frame.width, jpeg.frame.height))
    }

    /// Whether three components are YCbCr, as libjpeg tells it.
    fn is_ycbcr(&self) -> bool {
        let named: Vec<u8> = self.frame.components.iter().map(|c| c.id).collect();
        match (self.jfif, self.adobe) {
            (true, _) => true,
            (false, Some(transform)) => transform != 0,
            (false, None) => named != b"RGB",
        }
    }
}

/// The table of a slot, if one has been given.
fn slot(tables: &[Option<Table>; 4], slot: u8) -> Result<Option<&Table>, Refused> {
    tables
        .get(usize::from(slot))
        .map(Option::as_ref)
        .ok_or(Refused)
}

/// The blocks of one component, filled scan by scan.
struct Coefficients {
    /// The samples of the picture it holds across and down.
    width: usize,
    height: usize,
    /// Blocks in a row and rows of blocks that hold samples of the picture.
    columns: usize,
    rows: usize,
    /// Blocks in a row as kept, a whole number of MCUs.
    stride: usize,
    blocks: Vec<Block>,
    /// The bit each coefficient, in zigzag order, is known down to.
    known: [Option<u32>; 64],
    /// Its table as it stood at the component's first scan.
    quantization: Option<[u16; 64]>,
}

struct Decoder {
    coefficients: Vec<Coefficients>,
    /// The MCUs across and down of a scan of all components.
    mcus: (usize, usize),
    /// Blocks an MCU holds of the first component, across and down.
    coarseness: (usize, usize),
}

impl Decoder {
    /// Takes the frame if it is of a kind that is decoded.
    fn new(jpeg: &Jpeg<'_>) -> Result<Self, Refused> {
        let frame = &jpeg.frame;
        if jpeg.frames != 1 || !matches!(frame.kind, 0xc0..=0xc2) {
            return Err(Refused);
        }
        // One component is never interleaved: its factors do not matter.
        let coarseness = match frame.components[..] {
            [_] => (1, 1),
            [luma, blue, red] => {
                let plain = [blue, red].iter().all(|c| (c.across, c.down) == (1, 1));
                let luma = (luma.across, luma.down);
                if !plain || !matches!(luma, (1, 1) | (2, 1) | (2, 2)) || !jpeg.is_ycbcr() {
                    return Err(Refused);
                }
                luma
            }
            _ => return Err(Refused),
        };
        let mcus = (
            frame.width.div_ceil(8 * coarseness.0),
            frame.height.div_ceil(8 * coarseness.1),
        );
        // A block takes a bit at least: a file cannot ask for more memory
        // than its length pays for.
        if mcus.0 * mcus.1 > jpeg.file.len() * 8 {
            return Err(Refused);
        }
        let coefficients = (0..frame.components.len())
            .map(|index| {
                let (across, down) = if index == 0 { coarseness } else { (1, 1) };
                let width = (frame.width * across).div_ceil(coarseness.0);
                let height = (frame.height * down).div_ceil(coarseness.1);
                Coefficients {
                    width,
                    height,
                    columns: width.div_ceil(8),
                    rows: height.div_ceil(8),
                    stride: mcus.0 * across,
                    blocks: vec![[0; 64]; mcus.0 * across * mcus.1 * down],
                    known: [None; 64],
                    quantization: None,
                }
            })
            .collect();
        Ok(Self {
            coefficients,
            mcus,
            coarseness,
        })
    }

    /// Decodes the scan whose header segment begins at `at` and returns where
    /// its data was left.
    fn scan(&mut self, jpeg: &Jpeg<'_>, at: usize) -> Result<usize, Refused> {
        let (header, start) = segment(jpeg.file, at)?;
        let (&count, rest) = header.split_first().ok_or(Refused)?;
        let count = usize::from(count);
        if !(1..=self.coefficients.len()).contains(&count) || rest.len() != 2 * count + 3 {
            return Err(Refused);
        }
        let mut parts = Vec::with_capacity(count);
        for &[id, tables] in rest[..2 * count].as_chunks::<2>().0 {
            let components = &jpeg.frame.components;
            let index = components.iter().position(|c| c.id == id).ok_or(Refused)?;
            if parts.iter().any(|&(other, _)| other == index) {
                return Err(Refused);
            }
            let tables = Tables {
                dc: slot(&jpeg.dc, tables >> 4)?,
                ac: slot(&jpeg.ac, tables & 15)?,
            };
            parts.push((index, tables));
        }
        let progressive = jpeg.frame.kind == 0xc2;
        let band = self.take_band(progressive, &parts, &rest[2 * count..])?;
        // libjpeg checks the DC tables of a scan that decodes with them.
        let reads_dc = band.first == 0 && band.high == 0;
        let unfit = |tables: &Tables<'_>| tables.dc.is_some_and(|dc| !dc.codes_differences());
        if reads_dc && parts.iter().any(|(_, tables)| unfit(tables)) {
            return Err(Refused);
        }
        for &(index, _) in &parts {
            let component = &mut self.coefficients[index];
            if component.quantization.is_none() {
                let slot = jpeg.frame.components[index].table;
                let table = jpeg.quantization.get(slot).copied().flatten();
                component.quantization = Some(table.ok_or(Refused)?);
            }
        }
        self.entropy(jpeg, start, progressive.then_some(band), &parts)
    }

    /// Checks that the band follows on what the scans before it gave, and
    /// records it.
    fn take_band(
        &mut self,
        progressive: bool,
        parts: &[(usize, Tables<'_>)],
        spectral: &[u8],
    ) -> Result<Band, Refused> {
        let band = if progressive {
            Band {
                first: usize::from(spectral[0]),
                last: usize::from(spectral[1]),
                high: u32::from(spectral[2] >> 4),
                low: u32::from(spectral[2] & 15),
            }
        } else {
            // A sequential scan gives everything, whatever it says here.
            Band {
                first: 0,
                last: 63,
                high: 0,
                low: 0,
            }
        };
        if progressive {
            let shape = if band.first == 0 {
                band.last == 0
            } else {
                band.first <= band.last && band.last < 64 && parts.len() == 1
            };
            if !shape || band.low > 13 || (band.high != 0 && band.high != band.low + 1) {
                return Err(Refused);
            }
        }
        let before = (band.high != 0).then_some(band.high);
        for &(index, _) in parts {
            for known in &mut self.coefficients[index].known[band.first..=band.last] {
                if *known != before {
                    return Err(Refused);
                }
                *known = Some(band.low);
            }
        }
        Ok(band)
    }

    /// The blocks of a scan from its entropy-coded data at `at`.
    fn entropy(
        &mut self,
        jpeg: &Jpeg<'_>,
        at: usize,
        band: Option<Band>,
        parts: &[(usize, Tables<'_>)],
    ) -> Result<usize, Refused> {
        // A scan of one component goes block by block, over those that hold
        // samples; a scan of more goes MCU by MCU.
        let interleaved = parts.len() > 1;
        let (across, down) = if interleaved {
            self.mcus
        } else {
            let only = &self.coefficients[parts[0].0];
            (only.columns, only.rows)
        };
        let mut bits = Bits::new(jpeg.file, at);
        let mut state = State::default();
        let mut restarts = 0u8;
        for mcu in 0..across * down {
            if jpeg.restart_interval > 0 && mcu > 0 && mcu % jpeg.restart_interval == 0 {
                let (code, after) = next_marker(jpeg.file, bits.position()).ok_or(Refused)?;
                if code != 0xd0 + restarts % 8 {
                    return Err(Refused);
                }
                restarts = restarts.wrapping_add(1);
                bits = Bits::new(jpeg.file, after);
                state = State::default();
            }
            let (column, row) = (mcu % across, mcu / across);
            for (nth, &(index, tables)) in parts.iter().enumerate() {
                let (wide, high) = match (interleaved, index) {
                    (true, 0) => self.coarseness,
                    _ => (1, 1),
                };
                let component = &mut self.coefficients[index];
                for y in row * high..(row + 1) * high {
                    for x in column * wide..(column + 1) * wide {
                        let block = &mut component.blocks[y * component.stride + x];
                        match band {
                            Some(band) => {
                                scan::progressive(&mut bits, tables, band, &mut state, nth, block)?
                            }
                            None => scan::sequential(
                                &mut bits,
                                tables,
                                &mut state.predictors[nth],
                                block,
                            )?,
                        }
                    }
                }
            }
        }
        Ok(bits.position())
    }

    /// The picture, once every coefficient of every component is known in full.
    fn finish(self, (width, height): (usize, usize)) -> Result<Rgb, Refused> {
        let complete = |c: &Coefficients| c.known.iter().all(|&known| known == Some(0));
        if !self.coefficients.iter().all(complete) {
            return Err(Refused);
        }
        let planes = self
            .coefficients
            .into_iter()
            .map(Coefficients::plane)
            .collect::<Result<Vec<_>, _>>()?;
        let (across, down) = self.coarseness;
        Ok(Rgb {
            width,
            height,
            data: colour::convert(&planes, across, down, width, height),
        })
    }
}

impl Coefficients {
    /// The samples the blocks give, cut to those of the picture.
    fn plane(self) -> Result<Plane, Refused> {
        let quantization = self.quantization.ok_or(Refused)?;
        let mut samples = vec![0; self.width * self.height];
        for row in 0..self.rows {
            for column in 0..self.columns {
                let block = &self.blocks[row * self.stride + column];
                let decoded = idct::samples(block, &quantization);
                let across = (self.width - column * 8).min(8);
                for y in 0..(self.height - row * 8).min(8) {
                    let start = (row * 8 + y) * self.width + column * 8;
                    samples[start..start + across].copy_from_slice(&decoded[y * 8..][..across]);
                }
            }
        }
        Ok(Plane {
            width: self.width,
            height: self.height,
            samples,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(code: u8, data: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0xff, code];
        bytes.extend((data.len() as u16 + 2).to_be_bytes());
        bytes.extend(data);
        bytes
    }

    /// An 8 by 8 frame of the components given as (id, sampling).
    fn frame(code: u8, components: &[(u8, u8)]) -> Vec<u8> {
        let mut data = vec![8, 0, 8, 0, 8, components.len() as u8];
        for &(id, sampling) in components {
            data.extend([id, sampling, 0]);
        }
        segment(code, &data)
    }

    /// A table whose only code, one zero bit, stands for `symbol`.
    fn huffman(class: u8, symbol: u8) -> Vec<u8> {
        let mut data = vec![class, 1];
        data.extend([0; 15]);
        data.push(symbol);
        segment(0xc4, &data)
    }

    /// A scan of the component 1 and its data.
    fn scan(first: u8, last: u8, data: u8) -> Vec<u8> {
        let mut bytes = segment(0xda, &[1, 1, 0, first, last, 0]);
        bytes.push(data);
        bytes
    }

    fn file(frame: Vec<u8>, dc_symbol: u8, scans: &[Vec<u8>]) -> Vec<u8> {
        let mut quantization = vec![0];
        quantization.extend([1; 64]);
        let mut bytes = vec![0xff, 0xd8];
        bytes.extend(segment(0xdb, &quantization));
        bytes.extend(frame);
        bytes.extend(huffman(0, dc_symbol));
        bytes.extend(huffman(0x10, 0));
        bytes.extend(scans.concat());
        bytes.extend([0xff, 0xd9]);
        bytes
    }

    fn grey() -> Vec<u8> {
        file(frame(0xc0, &[(1, 0x11)]), 0, &[scan(0, 63, 0x3f)])
    }

    fn decode(file: &[u8]) -> Result<Vec<u8>, Refused> {
        Ok(Jpeg::parse(file)?.decode()?.data)
    }

    #[test]
    fn a_flat_block_decodes_sequential_or_progressive() {
        let flat = Ok(vec![128; 8 * 8 * 3]);
        assert_eq!(decode(&grey()), flat);
        let progressive = frame(0xc2, &[(1, 0x11)]);
        let scans = [scan(0, 0, 0x7f), scan(1, 63, 0x7f)];
        assert_eq!(decode(&file(progressive, 0, &scans)), flat);
    }

    #[test]
    fn what_libjpeg_would_make_up_is_refused() {
        let whole = grey();
        let cut = &whole[..whole.len() - 2];
        assert_eq!(decode(cut), Err(Refused), "no end");
        let no_data = file(
            frame(0xc0, &[(1, 0x11)]),
            0,
            &[segment(0xda, &[1, 1, 0, 0, 63, 0])],
        );
        assert_eq!(decode(&no_data), Err(Refused), "no data");
        let dc_only = file(frame(0xc2, &[(1, 0x11)]), 0, &[scan(0, 0, 0x7f)]);
        assert_eq!(decode(&dc_only), Err(Refused), "a band never given");
    }

    #[test]
    fn a_dc_difference_of_more_than_15_bits_is_refused() {
        let wide = file(frame(0xc0, &[(1, 0x11)]), 16, &[scan(0, 63, 0x3f)]);
        assert_eq!(decode(&wide), Err(Refused));
    }

    #[test]
    fn other_kinds_of_jpeg_are_refused() {
        let four = [(1, 0x11), (2, 0x11), (3, 0x11), (4, 0x11)];
        let quarter = [(1, 0x41), (2, 0x11), (3, 0x11)];
        let rgb = [(b'R', 0x11), (b'G', 0x11), (b'B', 0x11)];
        for (what, frame) in [
            ("arithmetic", frame(0xc9, &[(1, 0x11)])),
            ("CMYK", frame(0xc0, &four)),
            ("4:1:1", frame(0xc0, &quarter)),
            ("RGB", frame(0xc0, &rgb)),
        ] {
            let file = file(frame, 0, &[scan(0, 63, 0x3f)]);
            assert_eq!(decode(&file), Err(Refused), "{what}");
        }
    }

    /// A progressive file of `count` scans, 64 to 127: one a coefficient, and
    /// for as many of them as it takes another of the last bit.
    fn scans(count: usize) -> Vec<u8> {
        let of = |k: u8, bits: u8| {
            let mut bytes = segment(0xda, &[1, 1, 0, k, k, bits]);
            bytes.push(0x7f);
            bytes
        };
        let mut scans = vec![of(0, 0)];
        for k in 1..64 {
            if usize::from(k) <= count - 64 {
                scans.extend([of(k, 0x01), of(k, 0x10)]);
            } else {
                scans.push(of(k, 0));
            }
        }
        assert_eq!(scans.len(), count);
        file(frame(0xc2, &[(1, 0x11)]), 0, &scans)
    }

    #[test]
    fn a_file_of_more_than_100_scans_is_refused_before_it_is_parsed() {
        assert!(Jpeg::parse(&scans(100)).is_ok());
        assert!(Jpeg::parse(&scans(101)).is_err());
    }

    #[test]
    fn the_decoder_counts_the_scans_it_reads() {
        let (most, more) = (scans(100), scans(101));
        let mut jpeg = Jpeg::parse(&most).unwrap();
        assert!(jpeg.decode().is_ok());
        // As if the count before had missed some.
        jpeg.file = &more;
        assert!(jpeg.decode().is_err());
    }

    /// The count of a file's scans would take a length after them.
    #[test]
    fn markers_without_a_segment_that_libjpeg_does_not_know_are_refused() {
        for code in [0xc8, 0xf0, 0xfd] {
            let mut file = grey();
            file.splice(2..2, [0xff, code]);
            assert_eq!(decode(&file), Err(Refused), "{code:x}");
        }
    }
}
