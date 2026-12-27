//! The gated attention over the tokens before a row, and the indexer's keys.

use super::{RMS_EPSILON, rms_norm, rope, sigmoid};
use crate::float::bf16_round;
use crate::qwen4::Dimensions;

pub struct Attention<'a> {
    pub dims: &'a Dimensions,
    pub query_norm: Vec<f32>,
    pub key_norm: Vec<f32>,
    pub indexer_query_norm: Vec<f32>,
    pub indexer_key_norm: Vec<f32>,
}

/// The tokens a lane has seen, a row of all KV heads each.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AttentionHistory {
    pub keys: Vec<Vec<f32>>,
    pub values: Vec<Vec<f32>>,
}

impl AttentionHistory {
    pub fn truncate(&mut self, tokens: usize) {
        self.keys.truncate(tokens);
        self.values.truncate(tokens);
    }
}

impl Attention<'_> {
    /// Adds the next token by its row of queries with their gates (head by
    /// head), keys and values, and gives the row the output projection takes.
    pub fn step(&self, history: &mut AttentionHistory, packed: &[f32]) -> Vec<f32> {
        self.push(history, packed);
        let tokens: Vec<usize> = (0..history.keys.len()).collect();
        self.read(history, packed, &tokens)
    }

    /// Adds the next token by its packed row.
    pub fn push(&self, history: &mut AttentionHistory, packed: &[f32]) {
        let d = self.dims;
        let head = d.head as usize;
        let position = history.keys.len() as u32;
        let (_, rest) = packed.split_at(2 * d.attention_width() as usize);
        let (keys, values) = rest.split_at(d.kv_width() as usize);
        let keys = keys.chunks_exact(head);
        let keys = keys.flat_map(|k| self.rotated(k, &self.key_norm, position));
        history.keys.push(keys.collect());
        history.values.push(values.to_vec());
    }

    /// The row the output projection takes for the history's last token, whose
    /// packed row this is, when it attends only `tokens`.
    pub fn read(&self, history: &AttentionHistory, packed: &[f32], tokens: &[usize]) -> Vec<f32> {
        let d = self.dims;
        let head = d.head as usize;
        let position = history.keys.len() as u32 - 1;
        let queries = &packed[..2 * d.attention_width() as usize];
        let group = (d.query_heads / d.kv_heads) as usize;
        let rows = queries.chunks_exact(2 * head).enumerate();
        rows.flat_map(|(h, row)| {
            let (query, gate) = row.split_at(head);
            let query = self.rotated(query, &self.query_norm, position);
            let read = attend(&query, history, tokens, h / group * head);
            let gated = read.into_iter().zip(gate);
            gated.map(|(x, &z)| bf16_round(bf16_round(x) * sigmoid(z)))
        })
        .collect()
    }

    /// The indexer's key of a block of tokens from `position` on: the mean of
    /// their raw keys, normalized and rotated to the first one's position.
    pub fn block_key(&self, raw: &[f32], position: u32) -> Vec<f32> {
        let columns = self.dims.indexer_head as usize;
        let tokens = raw.len() / columns;
        let mean = |c: usize| {
            let keys = raw.iter().skip(c).step_by(columns);
            keys.sum::<f32>() / tokens as f32
        };
        let mean: Vec<f32> = (0..columns).map(mean).collect();
        self.rotate(
            rms_norm(&mean, &self.indexer_key_norm, RMS_EPSILON),
            position,
        )
    }

    /// The indexer's queries of the token at `position`, each head of `raw`
    /// normalized and rotated.
    pub fn block_queries(&self, raw: &[f32], position: u32) -> Vec<f32> {
        let heads = raw.chunks_exact(self.dims.indexer_head as usize);
        heads
            .flat_map(|q| self.rotate(rms_norm(q, &self.indexer_query_norm, RMS_EPSILON), position))
            .collect()
    }

    fn rotated(&self, row: &[f32], norm: &[f32], position: u32) -> Vec<f32> {
        let normalized = rms_norm(row, norm, RMS_EPSILON).into_iter().map(bf16_round);
        self.rotate(normalized.collect(), position)
    }

    fn rotate(&self, row: Vec<f32>, position: u32) -> Vec<f32> {
        rotate(row, position, &self.dims.inverse_frequencies())
    }
}

/// Rotates dimension `i` with the one as many pairs after it as there are
/// frequencies; those past the pairs stay. In bf16.
pub(super) fn rotate(mut row: Vec<f32>, position: u32, inverse_frequencies: &[f32]) -> Vec<f32> {
    let table = rope(position, inverse_frequencies);
    for (i, (cosine, sine)) in table.iter().enumerate() {
        let (first, second) = (row[i], row[i + table.len()]);
        row[i] = first * cosine - second * sine;
        row[i + table.len()] = second * cosine + first * sine;
    }
    row.into_iter().map(bf16_round).collect()
}

/// The softmax of the scaled products of `query` with the keys of `tokens` at
/// columns `from` on, over the values there.
pub(super) fn attend(
    query: &[f32],
    history: &AttentionHistory,
    tokens: &[usize],
    from: usize,
) -> Vec<f32> {
    let scale = (query.len() as f64).sqrt().recip();
    let part = |row: &'_ Vec<f32>| row[from..][..query.len()].to_vec();
    let scores = tokens.iter().map(|&token| {
        let products = part(&history.keys[token]).into_iter().zip(query);
        scale
            * products
                .map(|(k, &q)| f64::from(k) * f64::from(q))
                .sum::<f64>()
    });
    let scores: Vec<f64> = scores.collect();
    let highest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = scores.iter().map(|s| (s - highest).exp()).collect();
    let total: f64 = weights.iter().sum();
    let mut read = vec![0.0; query.len()];
    for (&token, weight) in tokens.iter().zip(weights) {
        for (sum, v) in read.iter_mut().zip(part(&history.values[token])) {
            *sum += weight / total * f64::from(v);
        }
    }
    read.into_iter().map(|x| x as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::dimensions::QWEN4_35B;

    const HEAD: usize = 256;

    fn layer() -> Attention<'static> {
        Attention {
            dims: &QWEN4_35B,
            query_norm: vec![1.0; HEAD],
            key_norm: vec![1.0; HEAD],
            indexer_query_norm: vec![1.0; 128],
            indexer_key_norm: vec![1.0; 128],
        }
    }

    #[test]
    fn a_first_token_reads_its_own_value_through_the_gate() {
        let mut packed = vec![0.0; 9216];
        packed[8192 + 512..][..HEAD].fill(2.0);
        packed[8192 + 512 + HEAD..].fill(-4.0);
        let hidden = layer().step(&mut AttentionHistory::default(), &packed);
        // Eight query heads to a KV head; a zero gate halves.
        assert!(hidden[..8 * HEAD].iter().all(|&x| x == 1.0));
        assert!(hidden[8 * HEAD..].iter().all(|&x| x == -2.0));
    }

    #[test]
    fn equal_scores_average_the_values() {
        let mut history = AttentionHistory::default();
        for value in [1.0, 3.0] {
            let mut packed = vec![0.0; 9216];
            packed[8192 + 512..].fill(value);
            let hidden = layer().step(&mut history, &packed);
            assert_eq!(hidden[0], if value == 1.0 { 0.5 } else { 1.0 });
        }
        history.truncate(1);
        assert_eq!((history.keys.len(), history.values.len()), (1, 1));
    }

    #[test]
    fn a_token_reads_only_those_it_attends() {
        let mut history = AttentionHistory::default();
        let mut packed = vec![0.0; 9216];
        for value in [1.0, 5.0, 3.0] {
            packed[8192 + 512..].fill(value);
            layer().push(&mut history, &packed);
        }
        assert_eq!(layer().read(&history, &packed, &[0, 2])[0], 1.0);
    }

    #[test]
    fn rotation_keeps_the_norm_and_the_dimensions_past_the_pairs() {
        let row = vec![1.0; HEAD];
        assert_eq!(layer().rotate(row.clone(), 0), row);
        let turned = layer().rotate(row, 7);
        assert!((turned[0].powi(2) + turned[32].powi(2) - 2.0).abs() < 0.02);
        assert!((turned[0] - (7f32.cos() - 7f32.sin())).abs() < 0.01);
        assert!(turned[64..].iter().all(|&x| x == 1.0));
    }

    #[test]
    fn a_block_key_is_the_normalized_mean() {
        let raw: Vec<f32> = [1.0, 3.0, 5.0, 7.0]
            .iter()
            .flat_map(|&x| vec![x; 128])
            .collect();
        assert!(layer().block_key(&raw, 0).iter().all(|&x| x == 1.0));
    }
}
