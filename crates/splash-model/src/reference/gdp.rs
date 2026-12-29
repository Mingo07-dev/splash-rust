//! NemoChonk's gated delta products, one row after another.

use super::{project, rms_norm, sigmoid};
use crate::float::bf16_round;
use crate::nemochonk::Dimensions;

/// What a query's or a key's sum of squares takes before its root.
const LENGTH_EPSILON: f64 = 1e-6;

/// A layer's weights as stored.
pub struct Gdp<'a> {
    pub dims: &'a Dimensions,
    /// Each channel's taps, the oldest row's first.
    pub convolution: Vec<f32>,
    pub a: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub norm: Vec<f32>,
}

/// What a sequence carries from one row to the next.
#[derive(Clone, Debug, PartialEq)]
pub struct GdpState {
    /// The convolution inputs of the last rows, the oldest first.
    pub history: Vec<f32>,
    /// A matrix a head, a row of keys per value dimension.
    pub memory: Vec<f32>,
}

impl GdpState {
    pub fn new(dims: &Dimensions) -> Self {
        let carried = (dims.conv_taps - 1) * dims.gdp_mixed();
        Self {
            history: vec![0.0; carried as usize],
            memory: vec![0.0; (dims.gdp_width() * dims.gdp_key) as usize],
        }
    }
}

impl Gdp<'_> {
    /// Advances the state by a row of queries, keys, values and gate (`qkvg`)
    /// and one of betas and alphas, and gives the row the output projection
    /// takes.
    pub fn step(&self, state: &mut GdpState, qkvg: &[f32], beta_alpha: &[f32]) -> Vec<f32> {
        let d = self.dims;
        let (heads, writes) = (d.gdp_heads as usize, d.gdp_writes as usize);
        let (key, value) = (d.gdp_key as usize, d.gdp_value as usize);
        let (mixed, gate) = qkvg.split_at(d.gdp_mixed() as usize);
        let mixed = self.convolve(&mut state.history, mixed);
        let (queries, rest) = mixed.split_at(heads * key);
        let (keys, values) = rest.split_at(writes * heads * key);
        let (betas, alphas) = beta_alpha.split_at(writes * heads);

        let mut output = Vec::with_capacity(heads * value);
        for head in 0..heads {
            let memory = &mut state.memory[head * value * key..][..value * key];
            let step = softplus(alphas[head] + self.dt_bias[head]);
            let decay = (self.a[head] * step).exp();
            memory.iter_mut().for_each(|m| *m *= decay);
            for write in 0..writes {
                let at = write * heads + head;
                let values = &values[at * value..][..value];
                let direction = unit(&keys[at * key..][..key]);
                move_towards(memory, &direction, values, sigmoid(betas[at]));
            }
            let query = unit(&queries[head * key..][..key]);
            let scale = (key as f32).sqrt().recip();
            let gated = project(&query, memory, key)
                .into_iter()
                .zip(&gate[head * value..][..value])
                .map(|((read, _), &g)| read * scale * silu(g));
            let gated: Vec<f32> = gated.collect();
            let weight = &self.norm[head * value..][..value];
            output.extend(rms_norm(&gated, weight, f64::from(d.norm_epsilon)));
        }
        output.into_iter().map(bf16_round).collect()
    }

    /// The activated causal convolution of the row and those before it, which
    /// then lose their oldest to it.
    fn convolve(&self, history: &mut Vec<f32>, row: &[f32]) -> Vec<f32> {
        history.extend(row);
        let taps = self.convolution.chunks_exact(self.dims.conv_taps as usize);
        let mixed = taps.enumerate().map(|(channel, weights)| {
            let inputs = history.iter().skip(channel).step_by(row.len());
            silu(inputs.zip(weights).map(|(x, w)| x * w).sum())
        });
        let mixed = mixed.collect();
        history.drain(..row.len());
        mixed
    }
}

/// Moves what the memory holds for a key of unit length towards `values` by
/// `beta`.
fn move_towards(memory: &mut [f32], key: &[f32], values: &[f32], beta: f32) {
    for (row, value) in memory.chunks_exact_mut(key.len()).zip(values) {
        let delta = (value - project(key, row, key.len())[0].0) * beta;
        row.iter_mut().zip(key).for_each(|(m, k)| *m += delta * k);
    }
}

fn unit(row: &[f32]) -> Vec<f32> {
    let squares: f64 = row.iter().map(|&x| f64::from(x).powi(2)).sum();
    let scale = (squares + LENGTH_EPSILON).sqrt().recip();
    row.iter().map(|&x| (f64::from(x) * scale) as f32).collect()
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMALL: Dimensions = Dimensions {
        gdp_heads: 1,
        gdp_key: 2,
        gdp_value: 2,
        gdp_writes: 2,
        conv_taps: 2,
        ..crate::nemochonk::dimensions::NEMO_95B
    };

    /// A layer that passes its rows through but for their activation, and
    /// forgets nothing.
    fn small() -> Gdp<'static> {
        Gdp {
            dims: &SMALL,
            convolution: [0.0, 1.0].repeat(SMALL.gdp_mixed() as usize),
            a: vec![0.0],
            dt_bias: vec![0.0],
            norm: vec![1.0; 2],
        }
    }

    #[test]
    fn a_full_beta_replaces_what_the_memory_holds_for_a_key() {
        let key = [0.6, 0.8];
        let mut memory = vec![0.0; 4];
        move_towards(&mut memory, &key, &[5.0, 1.0], 1.0);
        move_towards(&mut memory, &key, &[2.0, -3.0], 1.0);
        let held = project(&key, &memory, 2);
        assert!((held[0].0 - 2.0).abs() < 1e-6 && (held[1].0 + 3.0).abs() < 1e-6);
        // Nothing for the direction no key had.
        let across = project(&[-0.8, 0.6], &memory, 2);
        assert!(across.iter().all(|(x, _)| x.abs() < 1e-6));
    }

    #[test]
    fn a_query_reads_the_values_of_the_write_whose_key_it_is() {
        // Activated values keep their sign, so the keys are along the axes.
        let qkvg = [0.0, 9.0, 9.0, 0.0, 0.0, 9.0, 1.0, 1.0, 8.0, 4.0, 50.0, 50.0];
        let output = small().step(&mut GdpState::new(&SMALL), &qkvg, &[50.0, 50.0, 0.0]);
        // The second write's 8 and 4, normalized.
        let ratio = silu(8.0) / silu(4.0);
        assert!((output[0] / output[1] - ratio).abs() < 0.02, "{output:?}");
        assert!((output[0].powi(2) + output[1].powi(2) - 2.0).abs() < 0.02);
    }

    #[test]
    fn a_row_mixes_with_the_one_before_it_only() {
        let mut layer = small();
        layer.convolution = [1.0, 0.0].repeat(SMALL.gdp_mixed() as usize);
        let mut history = vec![0.0; SMALL.gdp_mixed() as usize];
        let row = |x: f32| vec![x; SMALL.gdp_mixed() as usize];
        assert_eq!(layer.convolve(&mut history, &row(1.0)), row(0.0));
        assert_eq!(layer.convolve(&mut history, &row(2.0)), row(silu(1.0)));
        assert_eq!(history, row(2.0));
    }

    #[test]
    fn the_memory_decays_by_the_softplus_of_alpha() {
        let mut layer = small();
        layer.a = vec![-1.0];
        let mut state = GdpState::new(&SMALL);
        state.memory = vec![1.0; 4];
        let off = [-1e9, -1e9];
        layer.step(&mut state, &[0.0; 12], &[off[0], off[1], 0.0]);
        // exp(-ln 2).
        assert!(state.memory.iter().all(|m| (m - 0.5).abs() < 1e-6));
    }
}
