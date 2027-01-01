//! OpenCV's cubic resize (`INTER_CUBIC`) of a picture taken as fp32, as
//! Mistral's processor does it in mistral_common 1.13.1 (2.0.0rc1 takes
//! `INTER_AREA` instead). No filter widens when it shrinks, and nothing is rounded
//! or clipped. The arithmetic is that of llama.cpp's
//! `resize_bicubic_opencv` (tools/mtmd/mtmd-image.cpp, e805ea6e, MIT; see
//! THIRD_PARTY_NOTICES.md).

use crate::picture::Rgb;

/// `picture` at `width` by `height`, both positive: the values of its pixels on
/// the scale of its bytes, though some lie past either end of it.
pub(crate) fn resize(picture: &Rgb, width: usize, height: usize) -> Vec<f32> {
    if (picture.width, picture.height) == (width, height) {
        return picture.data.iter().copied().map(f32::from).collect();
    }
    let columns = taps(picture.width, width);
    let mut values = Vec::with_capacity(width * height * 3);
    for row in taps(picture.height, height) {
        let lines = row
            .from
            .map(|line| &picture.data[line * picture.width * 3..]);
        for column in &columns {
            let mut sum = [0f32; 3];
            for (line, down) in lines.iter().zip(row.weights) {
                for (at, across) in column.from.iter().zip(column.weights) {
                    let weight = across * down;
                    for (sum, &value) in sum.iter_mut().zip(&line[at * 3..]) {
                        *sum += f32::from(value) * weight;
                    }
                }
            }
            values.extend(sum);
        }
    }
    values
}

/// The four samples one output sample is made of, and their weights.
struct Taps {
    from: [usize; 4],
    weights: [f32; 4],
}

fn taps(from: usize, to: usize) -> Vec<Taps> {
    const A: f32 = -0.75;
    let scale = from as f64 / to as f64;
    let near = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    (0..to)
        .map(|at| {
            // Narrowed before it is split, as OpenCV does.
            let position = ((at as f64 + 0.5) * scale - 0.5) as f32;
            let base = position.floor();
            let x = position - base;
            let y = 1.0 - x;
            let [first, second, third] = [A * x * y * y, near(x), near(y)];
            let last = from as i64 - 1;
            Taps {
                from: [-1, 0, 1, 2].map(|step| (base as i64 + step).clamp(0, last) as usize),
                weights: [first, second, third, 1.0 - first - second - third],
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row whose channels all hold `values`.
    fn grey(values: &[u8]) -> Rgb {
        Rgb {
            width: values.len(),
            height: 1,
            data: values.iter().flat_map(|&v| [v; 3]).collect(),
        }
    }

    fn channel(values: &[f32]) -> Vec<f32> {
        values.iter().step_by(3).copied().collect()
    }

    #[test]
    fn a_picture_of_the_size_asked_for_keeps_its_values() {
        assert_eq!(channel(&resize(&grey(&[3, 250]), 2, 1)), [3.0, 250.0]);
    }

    #[test]
    fn half_the_size_takes_the_four_samples_around_and_no_more() {
        // Between the second and the third: weights of -3/32 and 19/32.
        let halved = channel(&resize(&grey(&[0, 0, 0, 0, 255, 255, 255, 255]), 4, 1));
        assert_eq!(
            halved,
            [0.0, 0.0 - 255.0 * 3.0 / 32.0, 255.0 * 35.0 / 32.0, 255.0]
        );
    }

    #[test]
    fn past_an_edge_lies_the_edge() {
        let one = resize(&grey(&[90]), 3, 5);
        assert!(one.iter().all(|&v| (v - 90.0).abs() < 1e-4), "{one:?}");
        assert_eq!(one.len(), 45);
    }
}
