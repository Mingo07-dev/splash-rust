//! The first frame of a GIF as Pillow 13.0.0 gives it: on a canvas of the
//! screen's size, grown if the frame reaches past it, filled with the colour of
//! the transparent index or of index 0. ImageIO decodes the frame alone, from a
//! file rebuilt without transparency.

/// What the file is refused for; upstream says the same of each.
pub(crate) struct Refused;

pub(crate) const SIGNATURES: [&[u8]; 2] = [b"GIF87a", b"GIF89a"];
/// The entries of an LZW table.
const CODES: usize = 4096;

/// A reader of the bytes of a file, from the front.
struct Bytes<'a>(&'a [u8]);

impl<'a> Bytes<'a> {
    /// The next `count` bytes, or as many as are left.
    fn up_to(&mut self, count: usize) -> &'a [u8] {
        let (taken, rest) = self.0.split_at(count.min(self.0.len()));
        self.0 = rest;
        taken
    }

    fn exactly(&mut self, count: usize) -> Result<&'a [u8], Refused> {
        (self.0.len() >= count)
            .then(|| self.up_to(count))
            .ok_or(Refused)
    }

    fn byte(&mut self) -> Option<u8> {
        self.up_to(1).first().copied()
    }

    /// The next data sub-block; `None` at the block that ends them.
    fn block(&mut self) -> Option<&'a [u8]> {
        match self.byte() {
            None | Some(0) => None,
            Some(length) => Some(self.up_to(usize::from(length))),
        }
    }
}

fn u16_at(bytes: &[u8], at: usize) -> u32 {
    u32::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
}

/// The colours of a table, or `None` for one that names each index its own grey.
fn palette(table: &[u8]) -> Result<Option<&[u8]>, Refused> {
    for (index, colour) in table.chunks(3).enumerate() {
        if colour.iter().any(|&c| usize::from(c) != index) {
            return Ok(Some(table));
        }
        if colour.len() < 3 {
            return Err(Refused);
        }
    }
    Ok(None)
}

pub(crate) struct Gif<'a> {
    canvas: (u32, u32),
    /// Left, top, width and height of the frame.
    frame: (u32, u32, u32, u32),
    /// The frame's colours; `None` where an index is its own grey.
    colours: Option<&'a [u8]>,
    transparent: Option<u8>,
    interlaced: bool,
    code_size: u8,
    /// The LZW stream, out of its sub-blocks.
    data: Vec<u8>,
}

impl<'a> Gif<'a> {
    pub(crate) fn parse(file: &'a [u8]) -> Result<Self, Refused> {
        let mut bytes = Bytes(file);
        let screen = bytes.exactly(13)?;
        let canvas = (u16_at(screen, 6), u16_at(screen, 8));
        let mut global = None;
        if screen[10] & 0x80 != 0 {
            global = palette(bytes.up_to(3 << ((screen[10] & 7) + 1)))?;
        }
        let mut transparent = None;
        loop {
            match bytes.byte().ok_or(Refused)? {
                b';' => return Err(Refused),
                b'!' => extension(&mut bytes, &mut transparent)?,
                b',' => break,
                _ => {}
            }
        }
        let descriptor = bytes.exactly(9)?;
        let (x, y) = (u16_at(descriptor, 0), u16_at(descriptor, 2));
        let (width, height) = (u16_at(descriptor, 4), u16_at(descriptor, 6));
        if width == 0 || height == 0 {
            return Err(Refused);
        }
        let flags = descriptor[8];
        let mut colours = global;
        if flags & 0x80 != 0 {
            colours = palette(bytes.up_to(3 << ((flags & 7) + 1)))?;
        }
        let code_size = bytes.byte().ok_or(Refused)?;
        // Pillow decodes whole sub-blocks: one the file cuts gives no pixel.
        let mut data = Vec::new();
        while let Some(length) = bytes.byte().filter(|&length| length > 0) {
            let Ok(block) = bytes.exactly(usize::from(length)) else {
                break;
            };
            data.extend_from_slice(block);
        }
        Ok(Self {
            canvas: (canvas.0.max(x + width), canvas.1.max(y + height)),
            frame: (x, y, width, height),
            colours,
            transparent,
            interlaced: flags & 0x40 != 0,
            code_size,
            data,
        })
    }

    pub(crate) fn size(&self) -> (u32, u32) {
        self.canvas
    }

    /// Left, top, width and height of the frame on the canvas.
    pub(crate) fn frame(&self) -> (u32, u32, u32, u32) {
        self.frame
    }

    /// The colours of the indices, that of the transparent one white if `white`.
    fn colour_table(&self, white: bool) -> [u8; 768] {
        let mut table = [0; 768];
        match self.colours {
            Some(colours) => {
                let length = colours.len().min(768);
                table[..length].copy_from_slice(&colours[..length]);
            }
            None => {
                for (index, colour) in table.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    colour.fill(index as u8);
                }
            }
        }
        if let Some(index) = self.transparent.filter(|_| white) {
            table[usize::from(index) * 3..][..3].fill(255);
        }
        table
    }

    /// The colour of the canvas where the frame does not reach.
    pub(crate) fn fill(&self, white: bool) -> [u8; 3] {
        let at = usize::from(self.transparent.unwrap_or(0)) * 3;
        let table = self.colour_table(white);
        [table[at], table[at + 1], table[at + 2]]
    }

    /// The file ImageIO decodes, once the stream is known to hold every pixel
    /// of the frame. The caller has bounded the size of the canvas.
    pub(crate) fn rebuilt(&self, white: bool) -> Result<Vec<u8>, Refused> {
        let (_, _, width, height) = self.frame;
        if !(2..=8).contains(&self.code_size) {
            return Err(Refused);
        }
        check_stream(
            &self.data,
            self.code_size,
            u64::from(width) * u64::from(height),
        )?;
        let size = [(width as u16).to_le_bytes(), (height as u16).to_le_bytes()].concat();
        let mut file = b"GIF89a".to_vec();
        file.extend(&size);
        file.extend([0xf7, 0, 0]);
        file.extend(self.colour_table(white));
        file.extend([b',', 0, 0, 0, 0]);
        file.extend(&size);
        file.push(if self.interlaced { 0x40 } else { 0 });
        file.push(self.code_size);
        for block in self.data.chunks(255) {
            file.push(block.len() as u8);
            file.extend(block);
        }
        file.extend([0, b';']);
        Ok(file)
    }
}

fn extension(bytes: &mut Bytes<'_>, transparent: &mut Option<u8>) -> Result<(), Refused> {
    let label = bytes.byte().ok_or(Refused)?;
    let first = bytes.block();
    match (label, first) {
        (249, Some(block)) => {
            let &flags = block.first().ok_or(Refused)?;
            if block.len() < 3 {
                return Err(Refused);
            }
            if flags & 1 != 0 {
                *transparent = Some(*block.get(3).ok_or(Refused)?);
            }
        }
        // A comment ends with its blocks.
        (254, Some(_)) => {
            while bytes.block().is_some() {}
            return Ok(());
        }
        (254, None) => return Ok(()),
        (255, Some(block)) if block.starts_with(b"NETSCAPE2.0") => {
            bytes.block();
        }
        _ => {}
    }
    while bytes.block().is_some() {}
    Ok(())
}

/// Reads the LZW codes until `pixels` are known to come out of them. A stream
/// that ends before is refused, though Pillow takes one that says it ends.
fn check_stream(data: &[u8], code_size: u8, pixels: u64) -> Result<(), Refused> {
    let clear = 1usize << code_size;
    // The pixels each code stands for.
    let mut lengths = [1u16; CODES];
    let mut width = u32::from(code_size) + 1;
    let mut next = clear + 2;
    let mut previous = None;
    let (mut bits, mut held, mut made) = (0u32, 0u32, 0u64);
    let mut bytes = data.iter();
    while made < pixels {
        while held < width {
            bits |= u32::from(*bytes.next().ok_or(Refused)?) << held;
            held += 8;
        }
        let code = (bits & ((1 << width) - 1)) as usize;
        bits >>= width;
        held -= width;
        if code == clear {
            width = u32::from(code_size) + 1;
            next = clear + 2;
            previous = None;
            continue;
        }
        if code == clear + 1 {
            return Err(Refused);
        }
        let length = match previous {
            None if code < clear => 1,
            Some(last) if code < next => {
                if next < CODES {
                    lengths[next] = lengths[usize::from(last)] + 1;
                }
                lengths[code]
            }
            // The code being defined: the last one and its first pixel again.
            Some(last) if code == next && next < CODES => {
                lengths[next] = lengths[usize::from(last)] + 1;
                lengths[next]
            }
            _ => return Err(Refused),
        };
        if previous.is_some() && next < CODES {
            next += 1;
            if next == 1 << width && width < 12 {
                width += 1;
            }
        }
        made += u64::from(length);
        previous = Some(code as u16);
    }
    Ok(())
}
