//! The n-gram embedding of one row after another.

use super::{RMS_EPSILON, project, rms_norm, sigmoid};
use crate::float::bf16_round;
use crate::qwen4::Dimensions;

pub struct Ple<'a> {
    pub dims: &'a Dimensions,
    /// Each spans all streams.
    pub key_norm: Vec<f32>,
    pub query_norm: Vec<f32>,
    pub convolution_norm: Vec<f32>,
    /// Each channel's taps, the oldest row's first.
    pub convolution: Vec<f32>,
}

impl Ple<'_> {
    /// Adds the embedding to a row's streams by the projections of its
    /// gathered n-gram rows. `history` holds the convolution inputs of the
    /// rows before it, the oldest first.
    pub fn step(
        &self,
        history: &mut Vec<Vec<f32>>,
        key: &[f32],
        value: &[f32],
        streams: &[f32],
    ) -> Vec<f32> {
        let hidden = self.dims.hidden as usize;
        let (mut gated, mut input) = (Vec::new(), Vec::new());
        for s in 0..self.dims.streams as usize {
            let part = |row: &'_ [f32]| row[s * hidden..][..hidden].to_vec();
            let k = rms_norm(&part(key), &part(&self.key_norm), RMS_EPSILON);
            let q = rms_norm(&part(streams), &part(&self.query_norm), RMS_EPSILON);
            let score = project(&k, &q, hidden)[0].0 / (hidden as f32).sqrt();
            let gate = sigmoid(score.signum() * score.abs().max(1e-6).sqrt());
            let row: Vec<f32> = value.iter().map(|v| v * gate).collect();
            let normalized = rms_norm(&row, &part(&self.convolution_norm), RMS_EPSILON);
            input.extend(normalized.into_iter().map(bf16_round));
            gated.extend(row);
        }
        history.push(input);

        let taps = self.dims.conv_taps as usize;
        let dilation = self.dims.ple_ngram as usize;
        let convolved = |c: usize| -> f32 {
            let terms = (0..taps).filter_map(|k| {
                let row = (history.len() - 1).checked_sub((taps - 1 - k) * dilation)?;
                Some(self.convolution[c * taps + k] * history[row][c])
            });
            terms.sum()
        };
        let added = gated.iter().enumerate().map(|(c, g)| {
            let sum = convolved(c);
            g + sum * sigmoid(sum)
        });
        streams.iter().zip(added).map(|(x, a)| x + a).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::dimensions::QWEN4_35B;

    #[test]
    fn a_tap_reads_a_multiple_of_the_ngram_size_back() {
        let dims = Dimensions {
            hidden: 1,
            streams: 1,
            ..QWEN4_35B
        };
        let layer = Ple {
            dims: &dims,
            key_norm: vec![1.0],
            query_norm: vec![1.0],
            convolution_norm: vec![1.0],
            // Only the tap one dilation back.
            convolution: vec![0.0, 0.0, 64.0, 0.0],
        };
        let mut history = Vec::new();
        let mut added = |value: f32| layer.step(&mut history, &[1.0], &[value], &[1.0])[0] - 1.0;
        // Key and stream agree: the gate is sigmoid(1).
        let gated = 2.0 * sigmoid(1.0);
        assert!((added(2.0) - gated).abs() < 1e-4);
        assert!(added(0.0).abs() < 1e-4 && added(0.0).abs() < 1e-4);
        // The first row's input, normalized to one, by its tap.
        assert!((added(0.0) - 64.0).abs() < 1e-3);
        assert!(added(0.0).abs() < 1e-4);
    }
}
