//! What Muse Glimmer does apart from the other models.

use super::attention::{attend, rotate};
use super::{AttentionHistory, rms_norm, sigmoid};
use crate::float::bf16_round;
use crate::glimmer::kv::{LayerKind, WINDOW};

const HEAD: usize = 128;
const QUERY_HEADS: usize = 32;
const KV_HEADS: usize = 2;
/// What the norms of queries and keys add to a mean square.
const HEAD_EPSILON: f64 = 1e-5;

/// A logit as the head's softcap leaves it.
pub fn softcap(logit: f32, cap: f32) -> f32 {
    (f64::from(cap) * (f64::from(logit) / f64::from(cap)).tanh()) as f32
}

/// The gated attention over the tokens before a row.
pub struct GlimmerAttention {
    pub kind: LayerKind,
    pub query_norm: Vec<f32>,
    pub key_norm: Vec<f32>,
    /// Of the pairs a sliding layer rotates.
    pub inverse_frequencies: Vec<f32>,
}

impl GlimmerAttention {
    /// Adds the next token by its packed row: queries with their gates (head by
    /// head), keys and values.
    pub fn push(&self, history: &mut AttentionHistory, packed: &[f32]) {
        let position = history.keys.len();
        let (keys, values) = packed[2 * QUERY_HEADS * HEAD..].split_at(KV_HEADS * HEAD);
        let keys = keys.as_chunks::<HEAD>().0.iter();
        let keys = keys.flat_map(|key| self.head(key, &self.key_norm, position));
        history.keys.push(keys.collect());
        history.values.push(values.to_vec());
    }

    /// The row the output projection takes for the history's token at
    /// `position`, whose packed row this is.
    pub fn read(&self, history: &AttentionHistory, packed: &[f32], position: usize) -> Vec<f32> {
        let first = match self.kind {
            LayerKind::Sliding => position.saturating_sub(WINDOW as usize),
            LayerKind::Full => 0,
        };
        let tokens: Vec<usize> = (first..=position).collect();
        let heads = packed.as_chunks::<{ 2 * HEAD }>().0.iter();
        let gated = heads.take(QUERY_HEADS).enumerate().flat_map(|(h, row)| {
            let (query, gate) = row.split_at(HEAD);
            let query = self.head(query, &self.query_norm, position);
            let kv_head = h / (QUERY_HEADS / KV_HEADS);
            let read = attend(&query, history, &tokens, kv_head * HEAD);
            let gated = read.into_iter().zip(gate);
            gated.map(|(x, &z)| bf16_round(bf16_round(x) * sigmoid(z)))
        });
        gated.collect()
    }

    /// A head's queries or keys as the scores take them.
    fn head(&self, row: &[f32], norm: &[f32], position: usize) -> Vec<f32> {
        let normalized = rms_norm(row, norm, HEAD_EPSILON);
        let normalized = normalized.into_iter().map(bf16_round).collect();
        match self.kind {
            LayerKind::Sliding => rotate(normalized, position as u32, &self.inverse_frequencies),
            LayerKind::Full => normalized,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PACKED: usize = 2 * QUERY_HEADS * HEAD + 2 * KV_HEADS * HEAD;

    fn layer(kind: LayerKind) -> GlimmerAttention {
        GlimmerAttention {
            kind,
            query_norm: vec![1.0; HEAD],
            key_norm: vec![1.0; HEAD],
            inverse_frequencies: vec![0.0; HEAD / 2],
        }
    }

    /// A row whose scores are all equal, and whose gate halves.
    fn valued(value: f32) -> Vec<f32> {
        let mut packed = vec![0.0; PACKED];
        packed[PACKED - KV_HEADS * HEAD..].fill(value);
        packed
    }

    #[test]
    fn a_first_token_reads_its_own_value_through_the_gate() {
        let mut packed = valued(2.0);
        packed[PACKED - HEAD..].fill(-4.0);
        let layer = layer(LayerKind::Full);
        let mut history = AttentionHistory::default();
        layer.push(&mut history, &packed);
        let hidden = layer.read(&history, &packed, 0);
        // Sixteen query heads to a KV head.
        assert_eq!(hidden.len(), 32 * HEAD);
        assert!(hidden[..16 * HEAD].iter().all(|&x| x == 1.0));
        assert!(hidden[16 * HEAD..].iter().all(|&x| x == -2.0));
    }

    #[test]
    fn a_sliding_layer_sees_2047_tokens_before_a_row() {
        // Only the first token has a value.
        let last = 2048;
        let read = |kind, position| {
            let layer = layer(kind);
            let mut history = AttentionHistory::default();
            for token in 0..=last {
                let value = if token == 0 { 2048.0 } else { 0.0 };
                layer.push(&mut history, &valued(value));
            }
            layer.read(&history, &valued(0.0), position)[0]
        };
        assert_eq!(read(LayerKind::Sliding, 2047), 0.5);
        assert_eq!(read(LayerKind::Sliding, 2048), 0.0);
        assert!(read(LayerKind::Full, 2048) > 0.49);
    }

    #[test]
    fn only_a_sliding_layer_rotates() {
        let heads = [LayerKind::Sliding, LayerKind::Full].map(|kind| {
            let mut layer = layer(kind);
            layer.inverse_frequencies = vec![1.0; HEAD / 2];
            layer.head(&vec![1.0; HEAD], &layer.query_norm, 7)
        });
        assert!((heads[0][0] - (7f32.cos() - 7f32.sin())).abs() < 0.01);
        assert!((heads[0][64] - (7f32.cos() + 7f32.sin())).abs() < 0.01);
        assert_eq!(heads[1], vec![1.0; HEAD]);
    }
}
