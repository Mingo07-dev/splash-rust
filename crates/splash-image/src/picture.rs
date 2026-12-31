//! An 8-bit RGB picture and the eight ways a file can say it is turned.

/// Rows top to bottom, three bytes a pixel.
pub(crate) struct Rgb {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

/// `colour` over white, in the arithmetic of Pillow's `paste` with a mask.
pub(crate) fn over_white(colour: [u8; 3], alpha: u8) -> [u8; 3] {
    let alpha = u32::from(alpha);
    colour.map(|value| {
        let sum = 255 * (255 - alpha) + u32::from(value) * alpha + 128;
        (((sum >> 8) + sum) >> 8) as u8
    })
}

/// Whether the orientation `tag` (EXIF tag 274) swaps width and height.
pub(crate) fn swaps_sides(tag: u8) -> bool {
    (5..=8).contains(&tag)
}

/// `picture` turned upright, as `ImageOps.exif_transpose` of Pillow does.
pub(crate) fn upright(picture: Rgb, tag: u8) -> Rgb {
    if !(2..=8).contains(&tag) {
        return picture;
    }
    let Rgb {
        width: w,
        height: h,
        ..
    } = picture;
    let (width, height) = if swaps_sides(tag) { (h, w) } else { (w, h) };
    let mut data = Vec::with_capacity(picture.data.len());
    for y in 0..height {
        for x in 0..width {
            let (column, row) = match tag {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (y, h - 1 - x),
                7 => (w - 1 - y, h - 1 - x),
                _ => (w - 1 - y, x),
            };
            let at = (row * w + column) * 3;
            data.extend_from_slice(&picture.data[at..at + 3]);
        }
    }
    Rgb {
        width,
        height,
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_orientation_turns_a_picture_upright() {
        // Two rows of three: 1 2 3 / 4 5 6.
        let stored = [1u8, 2, 3, 4, 5, 6];
        let expected: [(u8, usize, [u8; 6]); 8] = [
            (1, 3, [1, 2, 3, 4, 5, 6]),
            (2, 3, [3, 2, 1, 6, 5, 4]),
            (3, 3, [6, 5, 4, 3, 2, 1]),
            (4, 3, [4, 5, 6, 1, 2, 3]),
            (5, 2, [1, 4, 2, 5, 3, 6]),
            (6, 2, [4, 1, 5, 2, 6, 3]),
            (7, 2, [6, 3, 5, 2, 4, 1]),
            (8, 2, [3, 6, 2, 5, 1, 4]),
        ];
        for (tag, width, values) in expected {
            let picture = Rgb {
                width: 3,
                height: 2,
                data: stored.iter().flat_map(|&v| [v; 3]).collect(),
            };
            let turned = upright(picture, tag);
            assert_eq!(turned.width, width, "{tag}");
            let found: Vec<u8> = turned.data.iter().step_by(3).copied().collect();
            assert_eq!(found, values, "{tag}");
        }
    }
}
