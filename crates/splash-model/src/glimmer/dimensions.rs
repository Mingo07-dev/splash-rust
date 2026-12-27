//! The family's fixed dimensions and their check against a GGUF.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/model/MuseGlimmer.hpp (`MuseGlimmerLayout`) and
//! MuseGlimmerGguf.cpp (`requireMetadata`; Apache-2.0; see NOTICE).

use splash_gguf::{Metadata, Value};

use crate::Result;
use crate::metadata::{mismatch, require_architecture, require_counts, require_float};
use crate::sampling::Sampling;
use crate::target::TargetSizes;

#[derive(Clone, Debug, PartialEq)]
pub struct Dimensions {
    pub layers: u32,
    pub hidden: u32,
    pub vocabulary: u32,
    pub mlp: u32,
    /// Every `full_attention_period`-th layer attends all keys, without
    /// rotation; the others the last `sliding_window`, rotated.
    pub full_attention_period: u32,
    /// Keys a row of a sliding layer attends, its own included.
    pub sliding_window: u32,

    pub query_heads: u32,
    pub kv_heads: u32,
    pub head: u32,
    pub rope_theta: f32,
    pub rotary_pairs: u32,

    pub norm_epsilon: f32,
    /// Of the norms a sublayer's output passes before it adds to the stream.
    pub post_norm_epsilon: f32,
    /// What the logits take before their softcap: in the final norm's weights
    /// here, as the head is linear.
    pub logit_multiplier: f64,
    pub logit_softcap: f32,
}

/// What a GGUF of this family names as its `general.architecture`.
pub const ARCHITECTURE: &str = "muse-glimmer";

/// The tokens that end a turn (upstream's `stopTokens`).
pub const STOP_TOKENS: [u32; 2] = [200_001, 200_008];

/// How tokens are chosen when a request does not say (upstream's
/// `MUSE_GLIMMER_SAMPLING` in `install/families.py`).
pub const DEFAULT_SAMPLING: Sampling = Sampling {
    temperature: 1.0,
    top_p: 0.95,
    top_k: 64,
    ..Sampling::GREEDY
};

/// Muse-Glimmer-1.5-30B.
pub const GLIMMER_30B: Dimensions = Dimensions {
    layers: 52,
    hidden: 6656,
    vocabulary: 202_048,
    mlp: 19_968,
    full_attention_period: 4,
    sliding_window: 2048,
    query_heads: 32,
    kv_heads: 2,
    head: 128,
    rope_theta: 5e5,
    rotary_pairs: 64,
    norm_epsilon: 1e-5,
    post_norm_epsilon: 1e-8,
    logit_multiplier: 0.196_116_135_138_184_04,
    logit_softcap: 20.0,
};

impl Dimensions {
    /// The dimensions of a GGUF of this family; an error names the first key
    /// that differs from them.
    pub fn from_metadata(metadata: &Metadata) -> Result<Self> {
        let d = GLIMMER_30B;
        require_architecture(metadata, ARCHITECTURE)?;
        let counts = [
            ("block_count", d.layers),
            ("embedding_length", d.hidden),
            ("feed_forward_length", d.mlp),
            ("attention.head_count", d.query_heads),
            ("attention.head_count_kv", d.kv_heads),
            ("attention.key_length", d.head),
            ("attention.value_length", d.head),
            ("attention.sliding_window", d.sliding_window),
        ]
        .map(|(key, count)| (key, u64::from(count)));
        require_counts(metadata, ARCHITECTURE, &counts)?;
        for (key, want) in [
            ("attention.layer_norm_rms_epsilon", d.norm_epsilon),
            ("rope.freq_base", d.rope_theta),
            ("logit_scale", d.logit_multiplier as f32),
            ("final_logit_softcapping", d.logit_softcap),
        ] {
            require_float(metadata, ARCHITECTURE, key, want)?;
        }
        d.check_sliding_layers(metadata)?;
        d.check_optional(metadata)?;
        Ok(d)
    }

    fn check_sliding_layers(&self, metadata: &Metadata) -> Result<()> {
        let key = format!("{ARCHITECTURE}.attention.sliding_window_pattern");
        let found = metadata.get(&key).and_then(Value::as_array);
        let want = (0..self.layers).map(|layer| Value::Bool(!self.is_full_attention(layer)));
        if !found.is_some_and(|found| found.iter().cloned().eq(want)) {
            let every = self.full_attention_period;
            let want = format!("a layer in {every} that does not slide");
            return Err(mismatch(&key, want, found));
        }
        Ok(())
    }

    /// The rotation's keys that a file may leave out.
    fn check_optional(&self, metadata: &Metadata) -> Result<()> {
        let states = |key: &str| metadata.get(&format!("{ARCHITECTURE}.{key}"));
        let key = "rope.dimension_count";
        if states(key).is_some() {
            let count = u64::from(2 * self.rotary_pairs);
            require_counts(metadata, ARCHITECTURE, &[(key, count)])?;
        }
        let key = "rope.freq_base_swa";
        if states(key).is_some() {
            require_float(metadata, ARCHITECTURE, key, self.rope_theta)?;
        }
        let key = "rope.scaling.type";
        let scaling = states(key);
        if scaling.is_some_and(|scaling| scaling.as_str() != Some("none")) {
            return Err(mismatch(&format!("{ARCHITECTURE}.{key}"), "none", scaling));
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

    /// Columns of the attention's queries (and of its gate).
    pub fn attention_width(&self) -> u32 {
        self.query_heads * self.head
    }

    pub fn kv_width(&self) -> u32 {
        self.kv_heads * self.head
    }

    /// The inverse frequency of each rotated pair.
    pub fn inverse_frequencies(&self) -> Vec<f32> {
        inverse_frequencies(self.rope_theta, self.rotary_pairs)
    }
}

/// The inverse frequency of each of `pairs` rotated pairs of base `theta`, by
/// the roundings of upstream 1.9.1: up to an ulp off those of 1.8.2, which is
/// enough to change a draft's logits.
pub fn inverse_frequencies(theta: f32, pairs: u32) -> Vec<f32> {
    let frequency = |pair| {
        let exponent = pair as f32 / pairs as f32;
        let power = f64::from(theta).powf(f64::from(exponent));
        1.0 / power as f32
    };
    (0..pairs).map(frequency).collect()
}

#[cfg(test)]
mod tests {
    use splash_gguf::parse_header;

    use super::*;

    /// A value of a test header, by its type's id in the format.
    #[derive(Clone, Debug)]
    enum Entry {
        U32(u32),
        F32(f32),
        Text(&'static str),
        Bools(Vec<bool>),
    }

    fn text(value: &str) -> Vec<u8> {
        [&(value.len() as u64).to_le_bytes(), value.as_bytes()].concat()
    }

    fn metadata(entries: &[(&str, Entry)]) -> Metadata {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend((entries.len() as u64).to_le_bytes());
        for (key, entry) in entries {
            bytes.extend(text(key));
            let (id, value) = match entry {
                Entry::U32(value) => (4u32, value.to_le_bytes().to_vec()),
                Entry::F32(value) => (6, value.to_le_bytes().to_vec()),
                Entry::Text(value) => (8, text(value)),
                Entry::Bools(values) => {
                    let mut array = 7u32.to_le_bytes().to_vec();
                    array.extend((values.len() as u64).to_le_bytes());
                    array.extend(values.iter().map(|&value| u8::from(value)));
                    (9, array)
                }
            };
            bytes.extend(id.to_le_bytes());
            bytes.extend(value);
        }
        parse_header(&bytes).unwrap().metadata
    }

    /// What the converter writes of the 30B.
    fn entries() -> Vec<(&'static str, Entry)> {
        vec![
            ("general.architecture", Entry::Text("muse-glimmer")),
            ("muse-glimmer.block_count", Entry::U32(52)),
            ("muse-glimmer.embedding_length", Entry::U32(6656)),
            ("muse-glimmer.feed_forward_length", Entry::U32(19_968)),
            ("muse-glimmer.attention.head_count", Entry::U32(32)),
            ("muse-glimmer.attention.head_count_kv", Entry::U32(2)),
            ("muse-glimmer.attention.key_length", Entry::U32(128)),
            ("muse-glimmer.attention.value_length", Entry::U32(128)),
            ("muse-glimmer.attention.sliding_window", Entry::U32(2048)),
            (
                "muse-glimmer.attention.sliding_window_pattern",
                Entry::Bools((0..52).map(|layer| layer % 4 != 3).collect()),
            ),
            (
                "muse-glimmer.attention.layer_norm_rms_epsilon",
                Entry::F32(1e-5),
            ),
            ("muse-glimmer.rope.freq_base", Entry::F32(500_000.0)),
            ("muse-glimmer.logit_scale", Entry::F32(0.196_116_13)),
            ("muse-glimmer.final_logit_softcapping", Entry::F32(20.0)),
        ]
    }

    /// The key an error of metadata names.
    fn refused(entries: &[(&str, Entry)]) -> String {
        match Dimensions::from_metadata(&metadata(entries)) {
            Err(crate::ModelError::Metadata { key, .. }) => key,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_converters_metadata_is_the_30bs() {
        let mut entries = entries();
        let read = |entries: &[_]| Dimensions::from_metadata(&metadata(entries)).unwrap();
        assert_eq!(read(&entries), GLIMMER_30B);
        entries.extend([
            ("muse-glimmer.rope.dimension_count", Entry::U32(128)),
            ("muse-glimmer.rope.freq_base_swa", Entry::F32(500_000.0)),
            ("muse-glimmer.rope.scaling.type", Entry::Text("none")),
        ]);
        assert_eq!(read(&entries), GLIMMER_30B);
    }

    #[test]
    fn each_key_that_is_missing_is_named() {
        for missing in 0..entries().len() {
            let mut entries = entries();
            let (key, _) = entries.remove(missing);
            assert_eq!(refused(&entries), key);
        }
    }

    #[test]
    fn each_value_that_differs_is_named() {
        for other in 0..entries().len() {
            let mut entries = entries();
            let key = entries[other].0;
            match &mut entries[other].1 {
                Entry::U32(value) => *value += 1,
                Entry::F32(value) => *value *= 1.001,
                Entry::Text(value) => *value = "qwen4exp",
                Entry::Bools(values) => values.swap(3, 4),
            }
            assert_eq!(refused(&entries), key);
        }
        for (key, value) in [
            ("muse-glimmer.rope.dimension_count", Entry::U32(64)),
            ("muse-glimmer.rope.freq_base_swa", Entry::F32(10_000.0)),
            ("muse-glimmer.rope.scaling.type", Entry::Text("yarn")),
        ] {
            let mut entries = entries();
            entries.push((key, value));
            assert_eq!(refused(&entries), key);
        }
    }

    #[test]
    fn every_fourth_layer_attends_all_keys() {
        let d = GLIMMER_30B;
        let full: Vec<u32> = (0..d.layers).filter(|&l| d.is_full_attention(l)).collect();
        assert_eq!((full.len(), full[0], full[1], full[12]), (13, 3, 7, 51));
    }

    #[test]
    fn inverse_frequencies_round_the_power_and_then_its_reciprocal() {
        let f = inverse_frequencies(5e5, 64);
        assert_eq!((f.len(), f[0]), (64, 1.0));
        // From 60 decimal digits; rounded once, those of pairs 2, 4 and 8 would
        // be an ulp less.
        let bits = [2, 4, 6, 8, 63].map(|pair: usize| f[pair].to_bits());
        let exact = [
            0x3f29_e1c6,
            0x3ee1_77bc,
            0x3e95_9ee3,
            0x3e46_93b0,
            0x3624_c2ff,
        ];
        assert_eq!(bits, exact);
    }

    #[test]
    fn derived_widths_match_the_tensor_shapes() {
        assert_eq!(GLIMMER_30B.attention_width(), 4096);
        assert_eq!(GLIMMER_30B.kv_width(), 256);
    }
}
