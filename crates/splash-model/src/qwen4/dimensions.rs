//! The family's fixed dimensions and their check against a GGUF.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/model/Qwen4Exp.hpp (`kQwen4_35BLayout`; Apache-2.0; see NOTICE).

use splash_gguf::header::Metadata;

use crate::sampling::Sampling;
use crate::target::TargetSizes;
use crate::{ModelError, Result};

#[derive(Clone, Debug, PartialEq)]
pub struct Dimensions {
    pub layers: u32,
    pub hidden: u32,
    pub vocabulary: u32,
    /// Every `full_attention_period`-th layer is a full attention layer.
    pub full_attention_period: u32,

    pub query_heads: u32,
    pub kv_heads: u32,
    pub head: u32,
    pub rope_theta: f32,
    pub rotary_pairs: u32,
    pub indexer_heads: u32,
    pub indexer_head: u32,
    /// Tokens the sparse attention keeps (blocks x tokens a block).
    pub indexer_tokens: u32,
    pub block_tokens: u32,

    pub gdn_key_heads: u32,
    pub gdn_value_heads: u32,
    pub gdn_head: u32,
    pub conv_taps: u32,

    pub experts: u32,
    pub experts_used: u32,
    pub expert_width: u32,

    pub streams: u32,
    pub hyper_rank: u32,

    pub ple_layer: u32,
    pub ple_ngram: u32,
    pub ple_heads_per_ngram: u32,
    pub ple_head: u32,
}

/// What a GGUF of this family names as its `general.architecture`.
pub const ARCHITECTURE: &str = "qwen4exp";

/// The tokens that end a text: `<|endoftext|>` and `<|im_end|>` (upstream's
/// `stopTokens` in `runtime/model/Qwen4Exp.hpp`).
pub const STOP_TOKENS: [u32; 2] = [248_044, 248_046];

/// How tokens are chosen when a request does not say (upstream's
/// `QWEN_SAMPLING` in `install/families.py`).
pub const DEFAULT_SAMPLING: Sampling = Sampling {
    temperature: 1.0,
    top_p: 0.95,
    top_k: 20,
    ..Sampling::GREEDY
};

/// Qwen4-35B-A3B, which M6 Cyber derives from.
pub const QWEN4_35B: Dimensions = Dimensions {
    layers: 40,
    hidden: 2048,
    vocabulary: 248_320,
    full_attention_period: 4,
    query_heads: 16,
    kv_heads: 2,
    head: 256,
    rope_theta: 1e7,
    rotary_pairs: 32,
    indexer_heads: 4,
    indexer_head: 128,
    indexer_tokens: 2048,
    block_tokens: 4,
    gdn_key_heads: 16,
    gdn_value_heads: 32,
    gdn_head: 128,
    conv_taps: 4,
    experts: 256,
    experts_used: 8,
    expert_width: 512,
    streams: 4,
    hyper_rank: 256,
    ple_layer: 1,
    ple_ngram: 3,
    ple_heads_per_ngram: 8,
    ple_head: 128,
};

impl Dimensions {
    /// The dimensions of a GGUF of this family; an error names the first key
    /// that differs from them.
    pub fn from_metadata(metadata: &Metadata) -> Result<Self> {
        let d = QWEN4_35B;
        let arch = metadata.get_str("general.architecture")?;
        if arch != Some(ARCHITECTURE) {
            return Err(mismatch("general.architecture", ARCHITECTURE, arch));
        }
        // The file counts its MTP layers as blocks.
        let mtp = metadata
            .get_u64("qwen4exp.nextn_predict_layers")?
            .unwrap_or(0);
        let expected: [(&str, u64); 25] = [
            ("block_count", u64::from(d.layers) + mtp),
            ("embedding_length", d.hidden.into()),
            ("full_attention_interval", d.full_attention_period.into()),
            ("attention.head_count", d.query_heads.into()),
            ("attention.head_count_kv", d.kv_heads.into()),
            ("attention.key_length", d.head.into()),
            ("attention.value_length", d.head.into()),
            ("rope.dimension_count", (2 * d.rotary_pairs).into()),
            ("attention.indexer.head_count", d.indexer_heads.into()),
            ("attention.indexer.key_length", d.indexer_head.into()),
            ("attention.indexer.top_k", d.indexer_tokens.into()),
            ("ssm.group_count", d.gdn_key_heads.into()),
            ("ssm.time_step_rank", d.gdn_value_heads.into()),
            ("ssm.state_size", d.gdn_head.into()),
            ("ssm.inner_size", d.gdn_value_width().into()),
            ("ssm.conv_kernel", d.conv_taps.into()),
            ("expert_count", d.experts.into()),
            ("expert_used_count", d.experts_used.into()),
            ("expert_feed_forward_length", d.expert_width.into()),
            ("expert_shared_feed_forward_length", d.expert_width.into()),
            ("hyper_connection.count", d.streams.into()),
            ("hyper_connection.low_rank", d.hyper_rank.into()),
            ("ple.ngram_size", d.ple_ngram.into()),
            ("ple.heads_per_ngram", d.ple_heads_per_ngram.into()),
            ("embedding_length_per_layer_input", d.ple_head.into()),
        ];
        for (key, want) in expected {
            let key = format!("qwen4exp.{key}");
            let found = metadata.get_u64(&key)?;
            if found != Some(want) {
                return Err(mismatch(&key, want, found));
            }
        }
        let theta = metadata.get("qwen4exp.rope.freq_base");
        if !matches!(theta, Some(splash_gguf::header::Value::F32(t)) if *t == d.rope_theta) {
            return Err(mismatch("qwen4exp.rope.freq_base", d.rope_theta, theta));
        }
        d.check_layer_lists(metadata)?;
        Ok(d)
    }

    fn check_layer_lists(&self, metadata: &Metadata) -> Result<()> {
        let list = |key: &str| -> Option<Vec<Option<u64>>> {
            let values = metadata.get(key)?.as_array()?;
            Some(values.iter().map(|v| v.as_u64()).collect())
        };
        let key = "qwen4exp.ple.layers";
        let found = list(key);
        if found != Some(vec![Some(self.ple_layer.into())]) {
            return Err(mismatch(key, self.ple_layer, found));
        }
        let key = "qwen4exp.attention.compress_ratios";
        let found = list(key);
        let want: Vec<_> = (0..self.layers)
            .map(|l| {
                Some(if self.is_full_attention(l) {
                    self.block_tokens.into()
                } else {
                    0
                })
            })
            .collect();
        if !found.as_ref().is_some_and(|f| f.starts_with(&want)) {
            return Err(mismatch(
                key,
                "the block size on full attention layers",
                found,
            ));
        }
        Ok(())
    }

    pub fn sizes(&self) -> TargetSizes {
        TargetSizes {
            layers: self.layers,
            hidden: self.hidden,
            vocabulary: self.vocabulary,
        }
    }

    pub fn is_full_attention(&self, layer: u32) -> bool {
        (layer + 1).is_multiple_of(self.full_attention_period)
    }

    /// Layers whose mixer is a gated delta network: all but the attention's.
    pub fn gdn_layers(&self) -> u32 {
        self.gdn_index(self.layers)
    }

    pub fn attention_layers(&self) -> u32 {
        self.attention_index(self.layers)
    }

    /// The most tokens the dense attention reads: the blocks the sparse one
    /// keeps, and an open one, which both always read.
    pub fn dense_tokens(&self) -> u32 {
        self.indexer_tokens + self.block_tokens - 1
    }

    /// The most blocks a row of the sparse attention selects, beside its open
    /// one.
    pub fn top_blocks(&self) -> u32 {
        self.indexer_tokens / self.block_tokens
    }

    /// Attention layers before `layer`.
    pub fn attention_index(&self, layer: u32) -> u32 {
        layer / self.full_attention_period
    }

    /// GDN layers before `layer`.
    pub fn gdn_index(&self, layer: u32) -> u32 {
        layer - self.attention_index(layer)
    }

    /// Columns of the attention's queries (and of its gate).
    pub fn attention_width(&self) -> u32 {
        self.query_heads * self.head
    }

    pub fn kv_width(&self) -> u32 {
        self.kv_heads * self.head
    }

    pub fn gdn_key_width(&self) -> u32 {
        self.gdn_key_heads * self.gdn_head
    }

    pub fn gdn_value_width(&self) -> u32 {
        self.gdn_value_heads * self.gdn_head
    }

    /// Queries, keys and values, which the causal convolution mixes.
    pub fn gdn_qkv_width(&self) -> u32 {
        2 * self.gdn_key_width() + self.gdn_value_width()
    }

    pub fn stream_width(&self) -> u32 {
        self.streams * self.hidden
    }

    /// Width of the n-gram embedding's keys: n-grams of two tokens and up.
    pub fn ple_width(&self) -> u32 {
        (self.ple_ngram - 1) * self.ple_heads_per_ngram * self.ple_head
    }

    /// Rows before a step's that the n-gram embedding's convolution reads: its
    /// taps lie an n-gram apart.
    pub fn ple_history_rows(&self) -> u32 {
        (self.conv_taps - 1) * self.ple_ngram
    }

    /// The inverse frequency of each rotated pair.
    pub fn inverse_frequencies(&self) -> Vec<f32> {
        (0..self.rotary_pairs)
            .map(|pair| {
                self.rope_theta
                    .powf(-(pair as f32) / self.rotary_pairs as f32)
            })
            .collect()
    }
}

pub(super) fn mismatch(
    key: &str,
    expected: impl ToString,
    found: impl std::fmt::Debug,
) -> ModelError {
    ModelError::Metadata {
        key: key.into(),
        expected: expected.to_string(),
        found: format!("{found:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_fourth_layer_is_full_attention() {
        let full: Vec<u32> = (0..12)
            .filter(|&l| QWEN4_35B.is_full_attention(l))
            .collect();
        assert_eq!(full, [3, 7, 11]);
        assert_eq!([0, 2, 4, 8].map(|l| QWEN4_35B.gdn_index(l)), [0, 2, 3, 6]);
        assert_eq!([3, 7].map(|l| QWEN4_35B.attention_index(l)), [0, 1]);
        assert_eq!(QWEN4_35B.gdn_layers(), 30);
        assert_eq!(QWEN4_35B.attention_layers(), 10);
    }

    #[test]
    fn derived_widths_match_the_tensor_shapes() {
        assert_eq!(QWEN4_35B.attention_width(), 4096);
        assert_eq!(QWEN4_35B.kv_width(), 512);
        assert_eq!(QWEN4_35B.gdn_qkv_width(), 8192);
        assert_eq!(QWEN4_35B.stream_width(), 8192);
    }

    #[test]
    fn inverse_frequencies_fall_from_one() {
        let f = QWEN4_35B.inverse_frequencies();
        assert_eq!((f.len(), f[0]), (32, 1.0));
        // theta^(-1/2) at the middle pair.
        assert!((f[16] - 1e7f32.powf(-0.5)).abs() < 1e-9);
    }
}
