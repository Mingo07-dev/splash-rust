//! The gated delta network, one row after another.

use super::{RMS_EPSILON, project, rms_norm, rms_scale, sigmoid};
use crate::float::bf16_round;
use crate::qwen4::Dimensions;

/// Scales of a normalized query and key: `1 / head` and `1 / sqrt(head)`.
fn query_key_scales(head: usize) -> [f32; 2] {
    [1.0 / head as f32, (1.0 / head as f32).sqrt()]
}

/// A layer's weights in the order the kernels read them: value heads grouped
/// by their key head.
pub struct Gdn<'a> {
    pub dims: &'a Dimensions,
    /// Each channel's taps, the oldest row's first.
    pub convolution: Vec<f32>,
    pub a: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub norm: Vec<f32>,
}

/// What a lane carries from one row to the next.
#[derive(Clone, Debug, PartialEq)]
pub struct GdnState {
    /// The convolution inputs of the last rows, the oldest first.
    pub history: Vec<f32>,
    /// A matrix a value head, a row of keys per value dimension.
    pub memory: Vec<f32>,
}

impl GdnState {
    pub fn new(dims: &Dimensions) -> Self {
        let carried = (dims.conv_taps - 1) * dims.gdn_qkv_width();
        let memory = dims.gdn_value_width() * dims.gdn_head;
        Self {
            history: vec![0.0; carried as usize],
            memory: vec![0.0; memory as usize],
        }
    }
}

impl Gdn<'_> {
    /// Advances the state by one row of queries, keys, values, gate, beta and
    /// alpha, and gives the row the output projection takes.
    pub fn step(&self, state: &mut GdnState, packed: &[f32]) -> Vec<f32> {
        let d = self.dims;
        let head = d.gdn_head as usize;
        let (keys, heads) = (d.gdn_key_heads as usize, d.gdn_value_heads as usize);
        let repeats = heads / keys;
        let (qkv, rest) = packed.split_at(d.gdn_qkv_width() as usize);
        let (gate, rest) = rest.split_at(d.gdn_value_width() as usize);
        let (beta, alpha) = rest.split_at(heads);

        let mixed = self.convolve(&mut state.history, qkv);
        let (queries, rest) = mixed.split_at(keys * head);
        let (key_rows, values) = rest.split_at(keys * head);
        let [query_scale, key_scale] = query_key_scales(head);
        let mut hidden = vec![0.0; heads * head];
        for h in 0..heads {
            let of = |rows: &'_ [f32], h: usize| rows[h * head..][..head].to_vec();
            let query = scaled(&of(queries, h / repeats), query_scale);
            let key = scaled(&of(key_rows, h / repeats), key_scale);
            let beta = bf16_round(sigmoid(beta[h]));
            let step = bf16_round(softplus(bf16_round(alpha[h] + self.dt_bias[h])));
            let decay = (self.a[h] * step).exp();
            let memory = &mut state.memory[h * head * head..][..head * head];
            let output = recur(memory, &query, &key, &of(values, h), decay, beta);
            // The output projection takes one repeat of all key heads after
            // another.
            let place = (h % repeats * keys + h / repeats) * head;
            let normalized = rms_norm(&output, &self.norm, RMS_EPSILON);
            for (i, (x, z)) in normalized.into_iter().zip(of(gate, h)).enumerate() {
                hidden[place + i] = bf16_round(bf16_round(x) * sigmoid(z));
            }
        }
        hidden
    }

    /// The activated causal convolution of the row and those before it, which
    /// then lose their oldest to it.
    fn convolve(&self, history: &mut Vec<f32>, row: &[f32]) -> Vec<f32> {
        let taps = self.dims.conv_taps as usize;
        history.extend(row);
        let mixed = self.convolution.chunks_exact(taps).enumerate();
        let mixed = mixed.map(|(channel, weights)| {
            let inputs = history.iter().skip(channel).step_by(row.len());
            let sum: f32 = inputs.zip(weights).map(|(x, w)| x * w).sum();
            let sum = bf16_round(sum);
            bf16_round(sum * sigmoid(sum))
        });
        let mixed = mixed.collect();
        history.drain(..row.len());
        mixed
    }
}

/// The row over its root mean square, by `scale`.
fn scaled(row: &[f32], scale: f32) -> Vec<f32> {
    let rms = rms_scale(row, RMS_EPSILON);
    row.iter()
        .map(|&x| bf16_round(bf16_round((f64::from(x) * rms) as f32) * scale))
        .collect()
}

/// Decays the memory, moves what it holds for the key towards the value by
/// `beta`, then reads the query from it.
fn recur(
    memory: &mut [f32],
    query: &[f32],
    key: &[f32],
    value: &[f32],
    decay: f32,
    beta: f32,
) -> Vec<f32> {
    let rows = memory.chunks_exact_mut(key.len()).zip(value);
    rows.map(|(row, &value)| {
        row.iter_mut().for_each(|s| *s *= decay);
        let held = project(row, key, key.len())[0].0;
        let delta = (value - held) * beta;
        row.iter_mut().zip(key).for_each(|(s, k)| *s += k * delta);
        bf16_round(project(row, query, query.len())[0].0)
    })
    .collect()
}

fn softplus(x: f32) -> f32 {
    x.exp().ln_1p()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_full_beta_replaces_what_the_memory_holds_for_a_key() {
        let key = [0.6, 0.8];
        let mut memory = vec![0.0; 4];
        recur(&mut memory, &key, &key, &[5.0, 1.0], 1.0, 1.0);
        let read = recur(&mut memory, &key, &key, &[2.0, -3.0], 1.0, 1.0);
        assert!((read[0] - 2.0).abs() < 1e-2 && (read[1] + 3.0).abs() < 1e-2);
        // Nothing for the direction no key had.
        let across = project(&memory, &[-0.8, 0.6], 2);
        assert!(across.iter().all(|(x, _)| x.abs() < 1e-6));
    }

    #[test]
    fn a_zero_beta_only_decays() {
        let mut memory = vec![1.0, 2.0];
        let read = recur(&mut memory, &[1.0, 1.0], &[1.0, 0.0], &[9.0], 0.5, 0.0);
        assert_eq!((memory, read), (vec![0.5, 1.0], vec![1.5]));
    }
}
