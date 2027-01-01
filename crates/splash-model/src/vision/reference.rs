//! A tower's operations in plain f32 on the CPU: slow, written from the
//! models' formulas and not from the kernels, which the tests check against
//! them.

use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::num::NonZero;
use std::thread;

use crate::reference::project;

/// The error function by its series of positive terms.
fn erf(x: f64) -> f64 {
    if x.abs() > 6.0 {
        return x.signum();
    }
    let (mut term, mut sum) = (x, x);
    let mut odd = 1.0;
    while term.abs() > 1e-17 * sum.abs() {
        odd += 2.0;
        term *= 2.0 * x * x / odd;
        sum += term;
    }
    2.0 / PI.sqrt() * (-x * x).exp() * sum
}

/// `x` times the share of a normal distribution below it.
pub fn gelu(x: f32) -> f32 {
    let x = f64::from(x);
    (0.5 * x * (1.0 + erf(x * FRAC_1_SQRT_2))) as f32
}

/// Each row of the weight's width less its mean over its deviation, `epsilon`
/// in its square, by the weight, plus the bias.
pub fn layer_norm(input: &[f32], [weight, bias]: [&[f32]; 2], epsilon: f32) -> Vec<f32> {
    let width = weight.len() as f64;
    let rows = input.chunks_exact(weight.len()).flat_map(|row| {
        let mean = row.iter().map(|&x| f64::from(x)).sum::<f64>() / width;
        let squares: f64 = row.iter().map(|&x| (f64::from(x) - mean).powi(2)).sum();
        let deviation = (squares / width + f64::from(epsilon)).sqrt();
        let scaled = row.iter().zip(weight.iter().zip(bias));
        scaled.map(move |(&x, (&w, &b))| {
            ((f64::from(x) - mean) / deviation * f64::from(w) + f64::from(b)) as f32
        })
    });
    rows.collect()
}

/// What each row of `queries` reads of all of `values`, in heads of `HEAD`
/// values, with the sum of the magnitudes of its terms.
pub fn attend<const HIDDEN: usize, const HEAD: usize>(
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
) -> Vec<(f32, f32)> {
    in_parallel(queries, HIDDEN, |queries| {
        let mut read = Vec::with_capacity(queries.len());
        for query in queries.as_chunks::<HIDDEN>().0 {
            for (head, query) in query.as_chunks::<HEAD>().0.iter().enumerate() {
                let of_head = |rows: &'_ [f32], row: usize| {
                    let at = row * HIDDEN + head * HEAD;
                    std::array::from_fn::<f32, HEAD, _>(|i| rows[at + i])
                };
                read.extend(read_head(
                    query,
                    keys.len() / HIDDEN,
                    |row| of_head(keys, row),
                    |row| of_head(values, row),
                ));
            }
        }
        read
    })
}

/// The mean of the values of `rows` rows, by the softmax of their keys' scores.
fn read_head<const HEAD: usize>(
    query: &[f32],
    rows: usize,
    key: impl Fn(usize) -> [f32; HEAD],
    value: impl Fn(usize) -> [f32; HEAD],
) -> [(f32, f32); HEAD] {
    let score = |row| {
        let terms = key(row).into_iter().zip(query);
        let sum: f64 = terms.map(|(k, &q)| f64::from(k) * f64::from(q)).sum();
        sum / (HEAD as f64).sqrt()
    };
    let scores: Vec<f64> = (0..rows).map(score).collect();
    let most = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = scores.iter().map(|score| (score - most).exp()).collect();
    let total: f64 = weights.iter().sum();
    let mut sums = [(0f64, 0f64); HEAD];
    for (row, weight) in weights.iter().enumerate() {
        for (sum, x) in sums.iter_mut().zip(value(row)) {
            let term = weight / total * f64::from(x);
            *sum = (sum.0 + term, sum.1 + term.abs());
        }
    }
    sums.map(|(sum, magnitude)| (sum as f32, magnitude as f32))
}

/// A projection by its stored values.
pub struct Dense {
    /// A row for each output.
    pub matrix: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Dense {
    pub fn project(&self, input: &[f32]) -> Vec<f32> {
        let columns = self.matrix.len() / self.bias.len();
        in_parallel(input, columns, |rows| {
            let sums = project(rows, &self.matrix, columns);
            let biases = self.bias.iter().cycle();
            sums.iter().zip(biases).map(|((x, _), b)| x + b).collect()
        })
    }
}

/// `x` times the share, by the approximation of the hyperbolic tangent.
pub fn gelu_tanh(x: f32) -> f32 {
    let x = f64::from(x);
    let bent = (2.0 / PI).sqrt() * (x + 0.044_715 * x.powi(3));
    (0.5 * x * (1.0 + bent.tanh())) as f32
}

/// A norm's weight and bias.
pub struct LayerNorm(pub [Vec<f32>; 2]);

impl LayerNorm {
    pub fn of(&self, rows: &[f32], epsilon: f32) -> Vec<f32> {
        layer_norm(rows, self.0.each_ref().map(Vec::as_slice), epsilon)
    }
}

/// The sums of two streams.
pub fn sum(one: &[f32], other: &[f32]) -> Vec<f32> {
    one.iter().zip(other).map(|(x, y)| x + y).collect()
}

/// `of` the rows of `width` values, in parts at once, their results in order.
fn in_parallel<T: Send>(
    rows: &[f32],
    width: usize,
    of: impl Fn(&[f32]) -> Vec<T> + Sync,
) -> Vec<T> {
    let threads = thread::available_parallelism().map_or(1, NonZero::get);
    let part = (rows.len() / width).div_ceil(threads).max(1) * width;
    thread::scope(|scope| {
        let of = &of;
        let parts = rows.chunks(part);
        let parts: Vec<_> = parts.map(|part| scope.spawn(move || of(part))).collect();
        let results = parts.into_iter().map(|part| part.join().expect("no panic"));
        results.flatten().collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_error_function_has_its_known_values() {
        for (x, value) in [
            (0.0, 0.0),
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (2.0, 0.995_322_265_018_952_7),
            (5.0, 0.999_999_999_998_462_5),
        ] {
            assert!((erf(x) - value).abs() < 1e-15, "{x}");
            assert_eq!(erf(-x), -erf(x));
        }
        assert_eq!([gelu(9.0), gelu(-20.0)], [9.0, 0.0]);
        assert!((gelu(-1.0) + 0.158_655_25).abs() < 1e-7);
    }

    #[test]
    fn a_normalized_row_has_no_mean_and_unit_variance() {
        let row = [1.0, 2.0, 3.0, 6.0];
        let out = layer_norm(&row, [&[1.0; 4], &[0.0; 4]], 1e-5);
        let deviation = 3.5f32.sqrt();
        for (x, y) in row.iter().zip(&out) {
            assert!((y - (x - 3.0) / deviation).abs() < 1e-5, "{out:?}");
        }
        let moved = layer_norm(&row, [&[2.0; 4], &[1.0; 4]], 1e-5);
        assert!((moved[0] - (2.0 * out[0] + 1.0)).abs() < 1e-6);
    }
}
