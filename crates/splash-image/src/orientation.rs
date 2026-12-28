//! Where a file says how it is to be turned: EXIF tag 274, else the
//! `tiff:Orientation` of its XMP. Follows `Image.getexif` of Pillow 13.0.0,
//! including what it gives up on, since upstream then leaves the picture as
//! stored.

/// The tag of EXIF that holds the orientation.
const ORIENTATION: u16 = 274;

/// An XMP packet as Pillow holds it.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Xmp<'a> {
    None,
    Packet(&'a [u8]),
    /// Held as a text where Pillow searches it as bytes, which raises.
    Unsearchable,
}

/// The EXIF block of a file.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Exif<'a> {
    None,
    Block(&'a [u8]),
    /// Present and not readable as bytes, which raises.
    Unreadable,
}

/// The orientation from 2 to 8 a file is turned by, else 1.
pub(crate) fn orientation(exif: Exif, xmp: Xmp) -> u8 {
    let tag = match exif {
        Exif::None => Tag::Absent,
        Exif::Block(block) => match exif_tag(block) {
            Some(tag) => tag,
            None => return 1,
        },
        Exif::Unreadable => return 1,
    };
    let value = match (tag, xmp) {
        (Tag::Value(value), _) => value,
        (Tag::Absent, Xmp::Packet(packet)) => xmp_value(packet),
        (Tag::Absent, _) => None,
    };
    value.filter(|v| (2..=8).contains(v)).unwrap_or(1)
}

/// What the first directory of an EXIF block says.
#[derive(Debug, PartialEq, Eq)]
enum Tag {
    Absent,
    /// Present; `None` if it holds no small whole number.
    Value(Option<u8>),
}

/// The orientation tag of a TIFF block, or `None` for a block that is not one.
fn exif_tag(mut block: &[u8]) -> Option<Tag> {
    for _ in 0..2 {
        block = block.strip_prefix(b"Exif\0\0").unwrap_or(block);
    }
    if block.is_empty() {
        return Some(Tag::Absent);
    }
    let big_endian = match block.get(..4)? {
        b"MM\0\x2a" | b"MM\x2a\0" => true,
        b"II\x2a\0" | b"II\0\x2a" => false,
        // BigTIFF is taken by name and then fails, as it does in Pillow.
        _ => return None,
    };
    let number = |bytes: &[u8]| -> u64 {
        let fold = |n, &b| n << 8 | u64::from(b);
        if big_endian {
            bytes.iter().fold(0, fold)
        } else {
            bytes.iter().rev().fold(0, fold)
        }
    };
    let start = number(block.get(4..8)?) as usize;
    Some(directory_tag(block, start, &number).map_or(Tag::Absent, Tag::Value))
}

/// The value of the orientation tag in the directory at `start`, if the
/// directory has one that Pillow keeps.
fn directory_tag(block: &[u8], start: usize, number: &dyn Fn(&[u8]) -> u64) -> Option<Option<u8>> {
    let take = |at: usize, len: usize| block.get(at..at.checked_add(len)?);
    let count = number(take(start, 2)?) as usize;
    let mut outside = 0u64;
    for index in 0..count {
        let entry = take(start + 2 + index * 12, 12)?;
        let (tag, kind) = (number(&entry[..2]) as u16, number(&entry[2..4]) as u16);
        let unit: u64 = match kind {
            1 | 2 | 6 | 7 => 1,
            3 | 8 => 2,
            4 | 9 | 11 | 13 => 4,
            5 | 10 | 12 | 16 => 8,
            _ => continue,
        };
        let size = unit * number(&entry[4..8]);
        let data = if size > 4 {
            outside += size;
            if outside > block.len() as u64 {
                continue;
            }
            // A value that runs past the end ends the reading of the directory.
            take(number(&entry[8..12]) as usize, size as usize)?
        } else {
            &entry[8..8 + size as usize]
        };
        if tag == ORIENTATION && !data.is_empty() {
            return Some(first_value(kind, &data[..unit as usize], number));
        }
    }
    None
}

/// The number the first value of a tag holds, if it is a small whole one.
fn first_value(kind: u16, data: &[u8], number: &dyn Fn(&[u8]) -> u64) -> Option<u8> {
    let whole = |value: f64| {
        (value.fract() == 0.0 && (0.0..=255.0).contains(&value)).then_some(value as u8)
    };
    match kind {
        3 | 4 | 6 | 8 | 9 | 13 | 16 => u8::try_from(number(data)).ok(),
        // A negative or zero denominator gives no orientation either.
        5 | 10 => whole(number(&data[..4]) as f64 / number(&data[4..]) as f64),
        11 => whole(f64::from(f32::from_bits(number(data) as u32))),
        12 => whole(f64::from_bits(number(data))),
        // Bytes and texts are no number.
        _ => None,
    }
}

/// The digit of the first `tiff:Orientation="d` or `tiff:Orientation>d`.
fn xmp_value(packet: &[u8]) -> Option<u8> {
    const NAME: &[u8] = b"tiff:Orientation";
    packet
        .windows(NAME.len())
        .enumerate()
        .filter(|(_, window)| *window == NAME)
        .find_map(|(at, _)| {
            let after = &packet[at + NAME.len()..];
            let digit = after
                .strip_prefix(b"=\"")
                .or_else(|| after.strip_prefix(b">"))?
                .first()?;
            digit.is_ascii_digit().then(|| digit - b'0')
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block with one entry of the orientation tag.
    fn block(big_endian: bool, kind: u16, count: u32, value: [u8; 4]) -> Vec<u8> {
        let short = |v: u16| {
            if big_endian {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            }
        };
        let long = |v: u32| {
            if big_endian {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            }
        };
        let mut block = if big_endian {
            b"MM\0\x2a".to_vec()
        } else {
            b"II\x2a\0".to_vec()
        };
        block.extend(long(8));
        block.extend(short(1));
        block.extend(short(ORIENTATION));
        block.extend(short(kind));
        block.extend(long(count));
        block.extend(value);
        block.extend([0; 4]);
        block
    }

    fn of_exif(block: &[u8]) -> u8 {
        orientation(Exif::Block(block), Xmp::None)
    }

    #[test]
    fn a_short_or_a_long_tag_of_either_byte_order_is_read() {
        assert_eq!(of_exif(&block(true, 3, 1, [0, 6, 0, 0])), 6);
        assert_eq!(of_exif(&block(false, 3, 1, [8, 0, 0, 0])), 8);
        assert_eq!(of_exif(&block(true, 4, 1, [0, 0, 0, 5])), 5);
        // Two values where one is expected: the first.
        assert_eq!(of_exif(&block(true, 3, 2, [0, 3, 0, 7])), 3);
        let mut prefixed = b"Exif\0\0Exif\0\0".to_vec();
        prefixed.extend(block(true, 3, 1, [0, 6, 0, 0]));
        assert_eq!(of_exif(&prefixed), 6);
    }

    #[test]
    fn a_malformed_or_odd_tag_leaves_the_picture_as_stored() {
        assert_eq!(of_exif(&block(true, 1, 1, [6, 0, 0, 0])), 1);
        assert_eq!(of_exif(&block(true, 2, 2, [b'6', 0, 0, 0])), 1);
        assert_eq!(of_exif(&block(true, 3, 1, [0, 9, 0, 0])), 1);
        assert_eq!(of_exif(b"MM\0\x2a"), 1);
        assert_eq!(of_exif(b"not a TIFF block"), 1);
        let cut = block(false, 3, 1, [8, 0, 0, 0]);
        assert_eq!(of_exif(&cut[..15]), 1);
    }

    #[test]
    fn xmp_is_read_where_exif_has_no_orientation() {
        let attribute = br#"<rdf:Description tiff:Orientation="3"/>"#;
        let element = b"<tiff:Orientation>8</tiff:Orientation>";
        assert_eq!(orientation(Exif::None, Xmp::Packet(attribute)), 3);
        assert_eq!(orientation(Exif::None, Xmp::Packet(element)), 8);
        let turned = block(true, 3, 1, [0, 6, 0, 0]);
        assert_eq!(orientation(Exif::Block(&turned), Xmp::Packet(element)), 6);
        let odd = block(true, 3, 1, [0, 0, 0, 0]);
        assert_eq!(orientation(Exif::Block(&odd), Xmp::Packet(element)), 1);
        assert_eq!(orientation(Exif::Unreadable, Xmp::Packet(element)), 1);
        assert_eq!(orientation(Exif::None, Xmp::Unsearchable), 1);
    }
}
