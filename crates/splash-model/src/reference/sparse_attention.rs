//! NemoChonk's attention over the keys its indexer selects, a row at a time.

use super::project;
use crate::float::bf16_round;
use crate::nemochonk::Dimensions;

/// Dimensions that share a scale, and the largest number of 8 bits (E4M3).
const SCALED: usize = 128;
const LARGEST: f32 = 448.0;

/// What the layer reads of its weights: the norm of the indexer's keys.
pub struct SparseAttention<'a> {
    pub dims: &'a Dimensions,
    pub key_norm: [Vec<f32>; 2],
}

/// Rows of tokens, one after another.
#[derive(Clone, Debug, Default)]
pub struct SparseKeys {
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
    pub index: Vec<f32>,
}

impl SparseAttention<'_> {
    /// The key and the value of a packed row, and its normalized indexer key,
    /// before [`in_8_bits`] rounds them.
    pub fn rows(&self, packed: &[f32], index: &[f32]) -> SparseKeys {
        let heads = &packed[self.dims.attention_width() as usize..];
        let (key, value) = heads.split_at(self.dims.head as usize);
        let [weight, bias] = &self.key_norm;
        let epsilon = f64::from(self.dims.layer_norm_epsilon);
        SparseKeys {
            keys: key.to_vec(),
            values: value.to_vec(),
            index: layer_norm(index, weight, bias, epsilon),
        }
    }

    /// What the indexer gives each of the first `tokens` tokens.
    pub fn scores(
        &self,
        stored: &SparseKeys,
        tokens: usize,
        queries: &[f32],
        weights: &[f32],
    ) -> Vec<f32> {
        let head = self.dims.indexer_head as usize;
        let scale = (self.dims.indexer_width() as f32).sqrt().recip();
        let mut scores = vec![0f64; tokens];
        for (query, weight) in queries.chunks_exact(head).zip(weights) {
            let weight = f64::from(weight * scale);
            let products = project(query, &stored.index[..tokens * head], head);
            for (score, (product, _)) in scores.iter_mut().zip(products) {
                *score += f64::from(product.max(0.0)) * weight;
            }
        }
        scores.into_iter().map(|s| s as f32).collect()
    }

    /// The heads' rows from the tokens at `positions`.
    pub fn attend(&self, stored: &SparseKeys, packed: &[f32], positions: &[usize]) -> Vec<f32> {
        let head = self.dims.head as usize;
        let row = |rows: &[f32], at: usize| rows[at * head..][..head].to_vec();
        let keys: Vec<f32> = positions
            .iter()
            .flat_map(|&at| row(&stored.keys, at))
            .collect();
        let scale = f64::from(self.dims.head).sqrt().recip();
        let queries = packed[..self.dims.attention_width() as usize].chunks_exact(head);
        let heads = queries.flat_map(|query| {
            let logits: Vec<f64> = project(query, &keys, head)
                .iter()
                .map(|(product, _)| f64::from(*product) * scale)
                .collect();
            let most = logits.iter().copied().fold(f64::MIN, f64::max);
            let shares: Vec<f64> = logits.iter().map(|x| (x - most).exp()).collect();
            let total: f64 = shares.iter().sum();
            let mut sum = vec![0f64; head];
            for (share, &at) in shares.iter().zip(positions) {
                let values = &stored.values[at * head..][..head];
                for (sum, &value) in sum.iter_mut().zip(values) {
                    *sum += share / total * f64::from(value);
                }
            }
            sum.into_iter().map(|x| bf16_round(x as f32))
        });
        heads.collect()
    }
}

/// The positions of the `count` best scores, those above the last of them
/// first, each in turn; of equal ones the first.
pub fn best_scores(scores: &[f32], count: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order.truncate(count);
    let least = order.last().map_or(0.0, |&last| scores[last]);
    order.sort_by_key(|&at| (scores[at] == least, at));
    order
}

/// Rounds each block of a row to 8-bit floats by its scale.
pub fn in_8_bits(row: &[f32]) -> Vec<f32> {
    let blocks = row.as_chunks::<SCALED>().0.iter().flat_map(|block| {
        let peak = block.iter().fold(1e-10f32, |peak, x| peak.max(x.abs()));
        let scale = f64::from(peak / LARGEST).log2().ceil().exp2() as f32;
        block.iter().map(move |x| e4m3(x / scale) * scale)
    });
    blocks.collect()
}

/// What rows stored in bytes hold, by the exponents of their blocks' scales.
pub fn from_8_bits(bytes: &[u8], scales: &[u8]) -> Vec<f32> {
    let blocks = bytes.as_chunks::<SCALED>().0.iter().zip(scales);
    let values = blocks.flat_map(|(block, &scale)| {
        let scale = f32::from_bits(u32::from(scale) << 23);
        block.iter().map(move |&byte| {
            let (exponent, fraction) = (i32::from(byte >> 3 & 15), f32::from(byte & 7));
            let size = match exponent {
                0 => fraction * 2f32.powi(-9),
                _ => (8.0 + fraction) * 2f32.powi(exponent - 10),
            };
            scale * if byte >> 7 == 0 { size } else { -size }
        })
    });
    values.collect()
}

/// The nearest number of three bits after the point, from 2^-6 up; under it, of
/// steps of 2^-9.
fn e4m3(x: f32) -> f32 {
    let size = x.abs().min(LARGEST);
    let step = 2f32.powi((size.log2().floor() as i32).max(-6) - 3);
    ((size / step).round_ties_even() * step).copysign(x)
}

fn layer_norm(row: &[f32], weight: &[f32], bias: &[f32], epsilon: f64) -> Vec<f32> {
    let width = row.len() as f64;
    let mean = row.iter().map(|&x| f64::from(x)).sum::<f64>() / width;
    let squares: f64 = row.iter().map(|&x| (f64::from(x) - mean).powi(2)).sum();
    let scale = (squares / width + epsilon).sqrt().recip();
    let normalized = row.iter().map(|&x| (f64::from(x) - mean) * scale);
    let shifted = normalized.zip(weight.iter().zip(bias));
    shifted
        .map(|(x, (&w, &b))| bf16_round((x * f64::from(w)) as f32 + b))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eight_bits_keep_three_after_the_point() {
        assert_eq!(e4m3(1.0), 1.0);
        assert_eq!(e4m3(-1.13), -1.125);
        assert_eq!(e4m3(1.98), 2.0);
        assert_eq!(e4m3(1000.0), LARGEST);
        assert_eq!(e4m3(0.003), 2f32.powi(-9) * 2.0);
        assert_eq!(e4m3(0.0), 0.0);
    }

    #[test]
    fn a_block_is_scaled_to_its_own_peak() {
        let mut row = vec![0.0; 2 * SCALED];
        row[0] = 448.0 * 8.0;
        row[1] = 1.0;
        row[SCALED] = 1.0;
        let stored = in_8_bits(&row);
        assert_eq!([stored[0], stored[SCALED]], [448.0 * 8.0, 1.0]);
        // Of steps of 8 / 512.
        assert_eq!(stored[1], 1.0);
        row[1] = 0.001;
        assert_eq!(in_8_bits(&row)[1], 0.0);
    }

    #[test]
    fn bytes_are_a_sign_four_bits_of_exponent_and_three_of_fraction() {
        let mut bytes = [0; SCALED];
        bytes[..5].copy_from_slice(&[0x38, 0xB9, 0x7E, 0x01, 0x08]);
        let values = from_8_bits(&bytes, &[128]);
        let small = 2f32.powi(-8);
        assert_eq!(values[..5], [2.0, -2.25, 2.0 * LARGEST, small, 8.0 * small]);
    }

    #[test]
    fn the_best_come_in_turn_and_the_first_of_the_equal_last() {
        let scores = [0.0, 3.0, 1.0, 1.0, 5.0, 1.0];
        assert_eq!(best_scores(&scores, 4), [1, 4, 2, 3]);
    }

    #[test]
    fn a_normalized_row_has_no_mean_and_one_as_variance() {
        let row = layer_norm(&[1.0, 3.0], &[1.0, 2.0], &[0.0, 0.5], 0.0);
        assert_eq!(row, [-1.0, 2.5]);
    }
}
