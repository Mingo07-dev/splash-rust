//! NemoChonk's residual streams: what a block reads of them and how its output
//! goes back.

use super::rms_norm;
use crate::float::bf16_round;

/// The streams of a row, each `hidden` wide, summed by `weights` and
/// normalized, bf16.
pub fn wide_read(row: &[f32], weights: &[f32], norm: &[f32], epsilon: f32) -> Vec<f32> {
    let hidden = norm.len();
    let sums: Vec<f32> = (0..hidden)
        .map(|c| {
            let streams = weights.iter().enumerate();
            streams.map(|(s, w)| w * row[s * hidden + c]).sum()
        })
        .collect();
    let normalized = rms_norm(&sums, norm, epsilon.into()).into_iter();
    normalized.map(bf16_round).collect()
}

/// The streams after a block: each takes `mix`, a row a stream, of all of them
/// and its share of `update`.
pub fn wide_write(row: &[f32], update: &[f32], mix: &[f32], shares: &[f32]) -> Vec<f32> {
    let hidden = update.len();
    let streams = shares.iter().zip(mix.chunks(shares.len()));
    let written = streams.flat_map(|(share, mix)| {
        update.iter().enumerate().map(move |(c, u)| {
            let own = mix.iter().enumerate().map(|(s, m)| m * row[s * hidden + c]);
            own.sum::<f32>() + share * u
        })
    });
    written.collect()
}

/// The square of the positive part of `x`, which a tanh keeps under 16.
pub fn clamped_square(x: f32) -> f32 {
    let clamped = (16.0 * (x / 16.0).tanh()).max(0.0);
    bf16_round(clamped * clamped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_read_weighs_the_streams_and_normalizes() {
        // Sums 3 and 4, of root mean square sqrt(12.5).
        let row = [1.0, 2.0, 1.0, 1.0, 1.0, 1.0];
        let read = wide_read(&row, &[1.0, 1.5, 0.5], &[1.0, 2.0], 0.0);
        for (got, want) in read.iter().zip([3.0, 8.0]) {
            assert!((got - want / 12.5f32.sqrt()).abs() < 0.01, "{got}");
        }
    }

    #[test]
    fn a_write_mixes_the_streams() {
        let row = [1.0, 10.0, 100.0];
        let mix = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0];
        let written = wide_write(&row, &[2.0], &mix, &[0.5, 0.0, 1.0]);
        assert_eq!(written, [2.0, 100.0, 13.0]);
    }

    #[test]
    fn a_large_input_is_held_under_the_clamp() {
        assert_eq!(clamped_square(-3.0), 0.0);
        assert!((clamped_square(1.0) - 1.0).abs() < 0.01);
        assert_eq!(clamped_square(1e6), 256.0);
    }
}
