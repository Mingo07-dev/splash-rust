//! The draft: the target's rows into each layer's context, and the rows it
//! gives for a block of tokens that follow it.

use super::attention::attend;
use super::{AttentionHistory, RMS_EPSILON, project, rms_norm, rope, sigmoid};
use crate::float::bf16_round;

/// Convolutions of two taps around a sublayer.
pub struct DraftConv {
    /// By stage and tap, a weight a channel.
    pub base: Vec<f32>,
    /// To a weight for each stage, tap and group of channels.
    pub kernel: Vec<f32>,
}

/// One layer's weights, the projections row-major.
pub struct DraftLayer {
    pub attention_norm: Vec<f32>,
    pub attention_conv: DraftConv,
    pub query: Vec<f32>,
    /// The keys' rows, then the values'.
    pub key_value: Vec<f32>,
    /// Of a head's width, as the queries' and keys' heads are normalized.
    pub query_norm: Vec<f32>,
    pub key_norm: Vec<f32>,
    pub output: Vec<f32>,
    pub mlp_norm: Vec<f32>,
    pub mlp_conv: DraftConv,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

pub struct Draft {
    pub context: Vec<f32>,
    pub context_norm: Vec<f32>,
    pub layers: Vec<DraftLayer>,
    pub norm: Vec<f32>,
    pub inverse_frequencies: Vec<f32>,
    /// Tokens before a block that its rows attend, less their place in it.
    pub window: usize,
}

impl DraftConv {
    /// The rows of a block by the taps of a `stage`, whose dynamic weights are
    /// in `dynamic`.
    pub fn apply(&self, stage: usize, rows: &[f32], dynamic: &[f32], hidden: usize) -> Vec<f32> {
        let taps = 2;
        let groups = dynamic.len() / (rows.len() / hidden) / (2 * taps);
        let value = |index: usize| {
            let (row, channel) = (index / hidden, index % hidden);
            let tap = |tap: usize| {
                let kind = stage * taps + tap;
                let own = dynamic[(row * 2 * taps + kind) * groups + channel * groups / hidden];
                rows[index - tap * hidden] * (self.base[kind * hidden + channel] + own)
            };
            (0..taps.min(row + 1)).map(tap).sum()
        };
        (0..rows.len()).map(value).collect()
    }
}

impl DraftLayer {
    /// Adds a context token by its row of keys and values.
    pub fn push(&self, history: &mut AttentionHistory, row: &[f32], frequencies: &[f32]) {
        let (keys, values) = row.split_at(row.len() / 2);
        let position = history.keys.len() as u32;
        let keys = rotated(keys, &self.key_norm, position, frequencies);
        history.keys.push(keys);
        history.values.push(values.to_vec());
    }

    /// What a block's rows of `queries` read from the `window` tokens up to
    /// theirs, given their keys and values.
    pub fn attend(
        &self,
        history: &AttentionHistory,
        queries: &[f32],
        key_values: &[f32],
        frequencies: &[f32],
        window: usize,
    ) -> Vec<f32> {
        let head = self.query_norm.len();
        let rows = key_values.len() / (self.key_value.len() / self.context_width());
        let (width, kv_width) = (queries.len() / rows, key_values.len() / rows / 2);
        let shared = width / kv_width;
        let mut history = history.clone();
        let rows = queries
            .chunks_exact(width)
            .zip(key_values.chunks_exact(2 * kv_width));
        rows.flat_map(|(queries, key_values)| {
            self.push(&mut history, key_values, frequencies);
            let length = history.keys.len();
            let tokens: Vec<usize> = (length.saturating_sub(window)..length).collect();
            let position = length as u32 - 1;
            let queries = rotated(queries, &self.query_norm, position, frequencies);
            let heads = queries.chunks_exact(head).enumerate();
            let read = heads.flat_map(|(h, q)| attend(q, &history, &tokens, h / shared * head));
            read.collect::<Vec<_>>()
        })
        .map(bf16_round)
        .collect()
    }

    fn context_width(&self) -> usize {
        self.attention_norm.len()
    }
}

impl Draft {
    /// Adds the context tokens of the target's captured rows.
    pub fn follow(&self, histories: &mut [AttentionHistory], captured: &[f32]) {
        let hidden = self.context_norm.len();
        let context = projected(captured, &self.context, self.context.len() / hidden);
        let context = rounded(rms_norm(&context, &self.context_norm, RMS_EPSILON));
        for (layer, history) in self.layers.iter().zip(histories) {
            let rows = projected(&context, &layer.key_value, hidden);
            let width = layer.key_value.len() / hidden;
            for row in rows.chunks_exact(width) {
                layer.push(history, row, &self.inverse_frequencies);
            }
        }
    }

    /// The normalized rows, which the vocabulary head and the selector take, of
    /// a block of embedded tokens after the context.
    pub fn propose(&self, histories: &[AttentionHistory], embedded: &[f32]) -> Vec<f32> {
        let width = self.norm.len();
        let mut hidden = embedded.to_vec();
        for (layer, history) in self.layers.iter().zip(histories) {
            let (norm, conv) = (&layer.attention_norm, &layer.attention_conv);
            hidden = around(conv, norm, &hidden, |rows| {
                let queries = projected(rows, &layer.query, width);
                let key_values = projected(rows, &layer.key_value, width);
                let frequencies = &self.inverse_frequencies;
                let read = layer.attend(history, &queries, &key_values, frequencies, self.window);
                projected(&read, &layer.output, layer.output.len() / width)
            });
            hidden = around(&layer.mlp_conv, &layer.mlp_norm, &hidden, |rows| {
                let gate = projected(rows, &layer.gate, width);
                let up = projected(rows, &layer.up, width);
                let gated = up.iter().zip(gate).map(|(up, z)| up * (z * sigmoid(z)));
                let gated: Vec<f32> = gated.map(bf16_round).collect();
                projected(&gated, &layer.down, layer.down.len() / width)
            });
        }
        rounded(rms_norm(&hidden, &self.norm, RMS_EPSILON))
    }
}

/// The rows plus a sublayer's of them, normalized before it and convolved on
/// both its sides.
fn around(
    conv: &DraftConv,
    norm: &[f32],
    rows: &[f32],
    sublayer: impl FnOnce(&[f32]) -> Vec<f32>,
) -> Vec<f32> {
    let hidden = norm.len();
    let normed = rounded(rms_norm(rows, norm, RMS_EPSILON));
    let dynamic = projected(&normed, &conv.kernel, hidden);
    let mixed = rounded(conv.apply(0, &normed, &dynamic, hidden));
    let branch = conv.apply(1, &sublayer(&mixed), &dynamic, hidden);
    let sums = rows.iter().zip(branch).map(|(x, b)| bf16_round(x + b));
    sums.collect()
}

fn projected(input: &[f32], weights: &[f32], columns: usize) -> Vec<f32> {
    let outputs = project(input, weights, columns);
    outputs.into_iter().map(|(x, _)| bf16_round(x)).collect()
}

fn rounded(values: Vec<f32>) -> Vec<f32> {
    values.into_iter().map(bf16_round).collect()
}

/// A row's heads normalized, then turned to `position`: a dimension with the
/// one half a head after it.
fn rotated(row: &[f32], norm: &[f32], position: u32, frequencies: &[f32]) -> Vec<f32> {
    let table = rope(position, frequencies);
    let turned = row.chunks_exact(norm.len()).flat_map(|head| {
        let head = rounded(rms_norm(head, norm, RMS_EPSILON));
        let (first, second) = head.split_at(table.len());
        let pairs = || first.iter().zip(second).zip(&table);
        let firsts = pairs().map(|((x, y), (c, s))| x * c - y * s);
        let seconds = pairs().map(|((x, y), (c, s))| y * c + x * s);
        firsts.chain(seconds).map(bf16_round).collect::<Vec<_>>()
    });
    turned.collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_convolution_reads_the_row_and_the_one_before() {
        let conv = DraftConv {
            // Two channels: by 1 and 2 before the sublayer, by 0 and 1 after.
            base: vec![1.0, 1.0, 2.0, 2.0, 0.0, 0.0, 1.0, 1.0],
            kernel: Vec::new(),
        };
        let rows = [1.0, 10.0, 100.0, 1000.0];
        let still = [0.0; 8];
        assert_eq!(conv.apply(0, &rows, &still, 2), [1.0, 10.0, 102.0, 1020.0]);
        assert_eq!(conv.apply(1, &rows, &still, 2), [0.0, 0.0, 1.0, 10.0]);
        // One group of both channels; the second row's own tap of stage 0.
        let mut dynamic = still;
        dynamic[4] = 1.0;
        let turned = conv.apply(0, &rows, &dynamic, 2);
        assert_eq!(turned, [1.0, 10.0, 202.0, 2020.0]);
    }

    #[test]
    fn a_row_turns_each_dimension_with_the_one_half_a_head_on() {
        let still = rotated(&[1.0, -1.0, 1.0, -1.0], &[1.0; 4], 0, &[1.0, 0.5]);
        assert_eq!(still, [1.0, -1.0, 1.0, -1.0]);
        let turned = rotated(&[1.0, 0.0, 0.0, 0.0], &[0.5; 4], 1, &[1.0, 0.5]);
        assert_eq!(turned[0], bf16_round(1f32.cos()));
        assert_eq!(turned[2], bf16_round(1f32.sin()));
        assert_eq!((turned[1], turned[3]), (0.0, 0.0));
    }
}
