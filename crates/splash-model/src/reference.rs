//! The operations in plain f32 on the CPU: slow, written from the model's
//! formulas and not from the kernels, which the tests check against them.

mod attention;
mod draft;
mod gdn;
mod gdp;
mod glimmer;
mod latent_moe;
mod moe;
mod ple;
mod sampling;
mod selection;
mod sparse_attention;
mod wide_residual;

pub use attention::{Attention, AttentionHistory};
pub use draft::{Draft, DraftConv, DraftLayer, DraftRules};
pub use gdn::{Gdn, GdnState};
pub use gdp::{Gdp, GdpState};
pub use glimmer::{GlimmerAttention, softcap};
pub use latent_moe::{UngatedExpert, biased_routes};
pub use moe::{Expert, moe_routes};
pub use ple::Ple;
pub use sampling::{distribution, draw, penalize, test_drawn};
pub use selection::{block_list, block_scores, select_blocks};
pub use sparse_attention::{SparseAttention, SparseKeys, best_scores, from_8_bits, in_8_bits};
pub use wide_residual::{clamped_square, wide_read, wide_write};

use crate::float::bf16_round;

/// What Qwen4's norms add to a mean square.
pub const RMS_EPSILON: f64 = 1e-6;

/// `input * weights` a row, with the sum of the magnitudes of its terms, the
/// scale rounding errors go by. `weights` is row-major, `columns` wide.
pub fn project(input: &[f32], weights: &[f32], columns: usize) -> Vec<(f32, f32)> {
    let mut outputs = Vec::with_capacity(input.len() / columns * (weights.len() / columns));
    for row in input.chunks_exact(columns) {
        for weight in weights.chunks_exact(columns) {
            let (sum, magnitude) = row.iter().zip(weight).fold((0.0, 0.0), |(s, m), (&x, &w)| {
                let term = f64::from(x) * f64::from(w);
                (s + term, m + term.abs())
            });
            outputs.push((sum as f32, magnitude as f32));
        }
    }
    outputs
}

/// `1 / sqrt(mean(row^2) + epsilon)`.
fn rms_scale(row: &[f32], epsilon: f64) -> f64 {
    let squares: f64 = row.iter().map(|&x| f64::from(x).powi(2)).sum();
    (squares / row.len() as f64 + epsilon).sqrt().recip()
}

/// Each row of the weight's width over its root mean square, by the weight.
/// Not rounded to bf16.
pub fn rms_norm(input: &[f32], weight: &[f32], epsilon: f64) -> Vec<f32> {
    let scaled = input.chunks_exact(weight.len()).flat_map(|row| {
        let scale = rms_scale(row, epsilon);
        row.iter()
            .zip(weight)
            .map(move |(&x, &w)| (f64::from(x) * scale * f64::from(w)) as f32)
    });
    scaled.collect()
}

/// One row's streams (`streams` rows of a hidden width) normalized each on its
/// own; the weight spans them all. Not rounded to bf16.
pub fn hyper_normalize(row: &[f32], weight: &[f32], streams: usize) -> Vec<f32> {
    let hidden = row.len() / streams;
    let normalized = row
        .chunks_exact(hidden)
        .zip(weight.chunks_exact(hidden))
        .flat_map(|(x, w)| rms_norm(x, w, RMS_EPSILON));
    normalized.collect()
}

/// A row's weight for each stream: twice the sigmoid of its injection logit,
/// averaged over the streams.
pub fn hyper_weights(normalized: &[f32], inject: &[f32], streams: usize) -> Vec<f32> {
    let logits = project(normalized, inject, normalized.len());
    logits
        .iter()
        .map(|&(logit, _)| 2.0 * sigmoid(logit / streams as f32))
        .collect()
}

/// The down projection's output averaged over the streams and activated.
pub fn hyper_low(down: f32, streams: usize) -> f32 {
    let x = down / streams as f32;
    x * sigmoid(x)
}

/// The mean over the streams of a row's normalized values by their gates.
pub fn hyper_mix(normalized: &[f32], gate: &[f32], streams: usize) -> Vec<f32> {
    let hidden = normalized.len() / streams;
    let value = |column: usize| {
        let at = |s: usize| s * hidden + column;
        let gated = (0..streams).map(|s| normalized[at(s)] * sigmoid(gate[at(s)]));
        gated.sum::<f32>() / streams as f32
    };
    (0..hidden).map(value).collect()
}

/// A row's streams plus the branch by each stream's weight.
pub fn hyper_combine(streams: &[f32], branch: &[f32], weights: &[f32]) -> Vec<f32> {
    let rows = streams.chunks_exact(branch.len()).zip(weights);
    rows.flat_map(|(x, &w)| x.iter().zip(branch).map(move |(&x, &b)| x + b * w))
        .collect()
}

/// The mean of a row's streams, bf16.
pub fn stream_mean(row: &[f32], streams: usize) -> Vec<f32> {
    let hidden = row.len() / streams;
    let mean = |c: usize| (0..streams).map(|s| row[s * hidden + c]).sum::<f32>() / streams as f32;
    (0..hidden).map(|c| bf16_round(mean(c))).collect()
}

/// The cosine and sine of each pair at a text position.
pub fn rope(position: u32, inverse_frequencies: &[f32]) -> Vec<(f32, f32)> {
    let angle = |&f: &f32| f64::from(position as f32 * f);
    inverse_frequencies
        .iter()
        .map(|f| (angle(f).cos() as f32, angle(f).sin() as f32))
        .collect()
}

/// The index of the highest value, the lowest on a tie.
pub fn argmax(values: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &value) in values.iter().enumerate() {
        if value > values[best] {
            best = i;
        }
    }
    best as u32
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_rows_are_dot_products_with_their_magnitudes() {
        let out = project(&[1.0, -2.0], &[3.0, 1.0, 0.5, 0.25], 2);
        assert_eq!(out, [(1.0, 5.0), (0.0, 1.0)]);
    }

    #[test]
    fn normalized_rows_have_unit_mean_square() {
        let out = rms_norm(&[3.0, -3.0, 0.0, 0.0], &[1.0, 2.0], RMS_EPSILON);
        assert!((out[0] - 1.0).abs() < 1e-6 && (out[1] + 2.0).abs() < 1e-6);
        assert_eq!(out[2..], [0.0, 0.0]);
    }

    #[test]
    fn a_zero_gate_halves_the_mean_of_the_streams() {
        assert_eq!(hyper_mix(&[1.0, 2.0, 3.0, 6.0], &[0.0; 4], 2), [1.0, 2.0]);
        assert_eq!(hyper_weights(&[1.0, 1.0], &[0.0; 4], 2), [1.0, 1.0]);
    }

    #[test]
    fn combining_adds_the_branch_by_each_streams_weight() {
        let out = hyper_combine(&[1.0, 1.0, 2.0, 2.0], &[10.0, 20.0], &[0.5, 0.0]);
        assert_eq!(out, [6.0, 11.0, 2.0, 2.0]);
        assert_eq!(stream_mean(&out, 2), [4.0, 6.5]);
    }

    #[test]
    fn the_first_of_equal_maxima_wins() {
        assert_eq!(argmax(&[0.0, 5.0, 1.0, 5.0]), 1);
    }
}
