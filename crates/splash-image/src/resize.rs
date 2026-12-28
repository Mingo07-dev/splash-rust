//! Pillow 13's Lanczos resize of 8-bit RGB, in its own arithmetic: weights in
//! f64, sums in fixed point, and the pass order it chooses from the sizes.

use crate::picture::Rgb;

/// Fraction bits of a fixed-point weight.
const PRECISION: u32 = 22;
/// The lobes of the filter.
const SUPPORT: f64 = 3.0;

/// `picture` resized to `width` by `height`, both positive; a side that does
/// not change is left as it is.
pub(crate) fn lanczos(picture: Rgb, width: usize, height: usize) -> Rgb {
    let grows_shorter = picture.height as i64 - height as i64;
    let grows_narrower = picture.width as i64 - width as i64;
    let vertical_first = grows_shorter >= 1 && grows_shorter > 2 * grows_narrower;
    if vertical_first {
        horizontal(vertical(picture, height), width)
    } else {
        vertical(horizontal(picture, width), height)
    }
}

/// The source samples one output sample takes, and their weights.
struct Taps {
    first: usize,
    weights: Vec<i32>,
}

fn taps(from: usize, to: usize) -> Vec<Taps> {
    let scale = from as f64 / to as f64;
    let filter_scale = scale.max(1.0);
    let support = SUPPORT * filter_scale;
    let inverse = 1.0 / filter_scale;
    (0..to)
        .map(|at| {
            let centre = (at as f64 + 0.5) * scale;
            let first = ((centre - support + 0.5) as i64).max(0) as usize;
            let end = ((centre + support + 0.5) as i64).min(from as i64) as usize;
            let mut weights: Vec<f64> = (first..end)
                .map(|i| filter((i as f64 - centre + 0.5) * inverse))
                .collect();
            let sum: f64 = weights.iter().sum();
            if sum != 0.0 {
                weights.iter_mut().for_each(|w| *w /= sum);
            }
            let fixed = |w: f64| {
                let half = if w < 0.0 { -0.5 } else { 0.5 };
                (half + w * f64::from(1u32 << PRECISION)) as i32
            };
            Taps {
                first,
                weights: weights.into_iter().map(fixed).collect(),
            }
        })
        .collect()
}

fn filter(x: f64) -> f64 {
    let sinc = |x: f64| {
        if x == 0.0 {
            1.0
        } else {
            let x = x * std::f64::consts::PI;
            x.sin() / x
        }
    };
    if (-SUPPORT..SUPPORT).contains(&x) {
        sinc(x) * sinc(x / SUPPORT)
    } else {
        0.0
    }
}

/// The weighted sum of the pixels `stride` bytes apart, one channel.
fn sample(source: &[u8], start: usize, stride: usize, weights: &[i32]) -> u8 {
    let mut sum = 1i64 << (PRECISION - 1);
    for (tap, &weight) in weights.iter().enumerate() {
        sum += i64::from(source[start + tap * stride]) * i64::from(weight);
    }
    (sum >> PRECISION).clamp(0, 255) as u8
}

fn horizontal(picture: Rgb, width: usize) -> Rgb {
    if picture.width == width {
        return picture;
    }
    let taps = taps(picture.width, width);
    let mut data = Vec::with_capacity(width * picture.height * 3);
    for row in picture.data.chunks_exact(picture.width * 3) {
        for tap in &taps {
            for channel in 0..3 {
                data.push(sample(row, tap.first * 3 + channel, 3, &tap.weights));
            }
        }
    }
    Rgb {
        width,
        height: picture.height,
        data,
    }
}

fn vertical(picture: Rgb, height: usize) -> Rgb {
    if picture.height == height {
        return picture;
    }
    let stride = picture.width * 3;
    let mut data = Vec::with_capacity(stride * height);
    for tap in taps(picture.height, height) {
        for at in 0..stride {
            data.push(sample(
                &picture.data,
                tap.first * stride + at,
                stride,
                &tap.weights,
            ));
        }
    }
    Rgb {
        width: picture.width,
        height,
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture whose channels all hold `values`, row by row.
    fn grey(width: usize, values: &[u8]) -> Rgb {
        Rgb {
            width,
            height: values.len() / width,
            data: values.iter().flat_map(|&v| [v; 3]).collect(),
        }
    }

    fn channel(picture: &Rgb) -> Vec<u8> {
        picture.data.iter().step_by(3).copied().collect()
    }

    #[test]
    fn a_flat_picture_stays_flat() {
        let resized = lanczos(grey(5, &[200; 35]), 9, 3);
        assert_eq!(channel(&resized), [200; 27]);
    }

    #[test]
    fn the_pass_order_is_the_one_pillow_takes() {
        // Noise, on which the two orders differ.
        let noise: Vec<u8> = (0..64u32 * 64)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
            .collect();
        let rows_first = vertical(horizontal(grey(64, &noise), 63), 21);
        let columns_first = horizontal(vertical(grey(64, &noise), 21), 63);
        assert_ne!(rows_first.data, columns_first.data);
        // 43 rows fewer and 1 column fewer: the vertical pass comes first.
        assert_eq!(lanczos(grey(64, &noise), 63, 21).data, columns_first.data);
        // 1 row fewer and 43 columns fewer: the horizontal pass comes first.
        let expected = vertical(horizontal(grey(64, &noise), 21), 63);
        assert_eq!(lanczos(grey(64, &noise), 21, 63).data, expected.data);
    }
}
