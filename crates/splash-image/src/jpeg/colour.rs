//! From the planes of the components to RGB, as libjpeg does it by default:
//! "fancy" upsampling of the colour planes and 16-bit fixed-point conversion
//! (`jdsample.c`, `jdcolor.c`; see THIRD_PARTY_NOTICES.md).

/// The samples of one component, cut to the part the picture covers.
pub(super) struct Plane {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) samples: Vec<u8>,
}

impl Plane {
    fn row(&self, y: usize) -> &[u8] {
        &self.samples[y * self.width..][..self.width]
    }
}

/// Writes row `y` of a plane brought up to the picture's size into `out`, the
/// plane holding one sample for `across` by `down` pixels (1 or 2 each, down
/// only with across).
fn upsample(plane: &Plane, across: usize, down: usize, y: usize, out: &mut [u8]) {
    let near = plane.row(y / down);
    if across == 1 {
        out.copy_from_slice(&near[..out.len()]);
        return;
    }
    // A plane of one or two columns is only repeated.
    if plane.width <= 2 {
        for (x, value) in out.iter_mut().enumerate() {
            *value = near[x / 2];
        }
        return;
    }
    let far = match (down, y % 2) {
        (1, _) => None,
        (_, 0) => Some((y / 2).saturating_sub(1)),
        _ => Some((y / 2 + 1).min(plane.height - 1)),
    };
    let far = far.map(|row| plane.row(row));
    // The column sums: the samples themselves, or three of the near row and
    // one of the far one.
    let column = |x: usize| match far {
        None => u32::from(near[x]),
        Some(far) => 3 * u32::from(near[x]) + u32::from(far[x]),
    };
    let (low, high, shift) = match far {
        None => (1, 2, 2),
        Some(_) => (8, 7, 4),
    };
    let last = plane.width - 1;
    for (x, value) in out.iter_mut().enumerate() {
        let at = x / 2;
        let this = column(at);
        let sum = if x % 2 == 0 {
            // The first value stands for its own left neighbour.
            match (at, far) {
                (0, None) => this << 2,
                (0, _) => 4 * this + low,
                _ => 3 * this + column(at - 1) + low,
            }
        } else {
            match (at == last, far) {
                (true, None) => this << 2,
                (true, _) => 4 * this + high,
                _ => 3 * this + column(at + 1) + high,
            }
        };
        *value = (sum >> shift) as u8;
    }
}

/// `x` in 16-bit fixed point.
const fn fixed(x: f64) -> i32 {
    (x * 65536.0 + 0.5) as i32
}

const HALF: i32 = 1 << 15;

fn rgb(y: u8, blue: u8, red: u8) -> [u8; 3] {
    let y = i32::from(y);
    let (blue, red) = (i32::from(blue) - 128, i32::from(red) - 128);
    let clamp = |value: i32| value.clamp(0, 255) as u8;
    [
        clamp(y + ((fixed(1.402) * red + HALF) >> 16)),
        clamp(y + ((-fixed(0.34414) * blue + HALF - fixed(0.71414) * red) >> 16)),
        clamp(y + ((fixed(1.772) * blue + HALF) >> 16)),
    ]
}

/// The RGB rows of a picture of `width` by `height`: of one grey plane, or of
/// a luma plane and two colour planes that are `across` by `down` as coarse.
pub(super) fn convert(
    planes: &[Plane],
    across: usize,
    down: usize,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let mut data = Vec::with_capacity(width * height * 3);
    match planes {
        [grey] => {
            for y in 0..height {
                data.extend(grey.row(y).iter().flat_map(|&v| [v; 3]));
            }
        }
        [luma, blue, red] => {
            let mut rows = [vec![0; width], vec![0; width]];
            for y in 0..height {
                upsample(blue, across, down, y, &mut rows[0]);
                upsample(red, across, down, y, &mut rows[1]);
                for ((&y, &b), &r) in luma.row(y).iter().zip(&rows[0]).zip(&rows[1]) {
                    data.extend(rgb(y, b, r));
                }
            }
        }
        _ => {}
    }
    data
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane(width: usize, samples: &[u8]) -> Plane {
        Plane {
            width,
            height: samples.len() / width,
            samples: samples.to_vec(),
        }
    }

    #[test]
    fn a_row_is_brought_up_by_three_to_one_weights() {
        let mut out = [0; 6];
        upsample(&plane(3, &[0, 100, 200]), 2, 1, 0, &mut out);
        assert_eq!(out, [0, 25, 75, 125, 175, 200]);
        let mut out = [0; 4];
        upsample(&plane(2, &[0, 100]), 2, 1, 0, &mut out);
        assert_eq!(out, [0, 0, 100, 100]);
    }

    #[test]
    fn a_row_between_two_takes_a_quarter_of_the_farther_one() {
        let chroma = plane(3, &[0, 0, 0, 160, 160, 160]);
        let mut out = [0; 6];
        upsample(&chroma, 2, 2, 1, &mut out);
        assert_eq!(out, [40; 6]);
        upsample(&chroma, 2, 2, 3, &mut out);
        assert_eq!(out, [160; 6]);
    }

    #[test]
    fn neutral_colour_leaves_the_luma() {
        assert_eq!(rgb(77, 128, 128), [77; 3]);
        assert_eq!(rgb(255, 255, 255), [255, 121, 255]);
    }
}
