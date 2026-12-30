//! The family's fixed dimensions and their check against a GGUF.
//!
//! Translated in part from iansltx/splash (bb82b06f),
//! runtime/model/NemoWeights.hpp and NemoWeights.cpp (Apache-2.0; see NOTICE).
//! Changes: only the files that name the family `nemochonk`.

use splash_gguf::{Metadata, Value};

use crate::Result;
use crate::metadata::{mismatch, require_architecture, require_counts, require_float};
use crate::sampling::Sampling;
use crate::target::{Taps, TargetSizes};

/// What a GGUF of this family names as its `general.architecture`.
pub const ARCHITECTURE: &str = "nemochonk";

/// The token that ends an answer, `</s>`.
pub const STOP_TOKENS: [u32; 1] = [2];

/// How tokens are chosen when a request does not say: as Mistral recommends for
/// its model. Neither the file nor iansltx's engine names any.
pub const DEFAULT_SAMPLING: Sampling = Sampling {
    temperature: 1.0,
    min_p: 0.005,
    ..Sampling::GREEDY
};

/// A layer's blocks: `M` mixes by gated delta products and `*` by sparse
/// attention; a dense network (`-`) or experts (`E`) may follow in the layer.
const PATTERN: &str = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixer {
    /// Gated delta products: a recurrence over the rows.
    Gdp,
    /// Attention of the keys an indexer selects.
    SparseAttention,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeedForward {
    Dense,
    Experts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerKind {
    pub mixer: Mixer,
    pub feed_forward: Option<FeedForward>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Dimensions {
    pub layers: u32,
    pub hidden: u32,
    pub vocabulary: u32,
    /// Residual streams of a row.
    pub streams: u32,

    pub gdp_heads: u32,
    pub gdp_key: u32,
    pub gdp_value: u32,
    /// Keys and values a row writes, one after the other.
    pub gdp_writes: u32,
    pub conv_taps: u32,

    pub query_heads: u32,
    pub head: u32,
    pub indexer_heads: u32,
    pub indexer_head: u32,
    /// Keys a row attends at most.
    pub selected_keys: u32,

    pub mlp: u32,
    pub experts: u32,
    pub experts_used: u32,
    /// Columns of what the routed experts take and give.
    pub latent: u32,
    pub expert_width: u32,
    /// What the routed experts' weights are multiplied by.
    pub routed_scale: f32,

    pub norm_epsilon: f32,
    /// Of the indexer's layer norms.
    pub layer_norm_epsilon: f32,
}

/// NemoChonk-Nano-95B-A7B.
pub const NEMO_95B: Dimensions = Dimensions {
    layers: 40,
    hidden: 3072,
    vocabulary: 262_144,
    streams: 3,
    gdp_heads: 24,
    gdp_key: 128,
    gdp_value: 64,
    gdp_writes: 3,
    conv_taps: 4,
    query_heads: 16,
    head: 256,
    indexer_heads: 4,
    indexer_head: 128,
    selected_keys: 2048,
    mlp: 12_288,
    experts: 512,
    experts_used: 10,
    latent: 768,
    expert_width: 4096,
    routed_scale: 3.16,
    norm_epsilon: 1e-5,
    layer_norm_epsilon: 1e-6,
};

impl Dimensions {
    /// The dimensions of a GGUF of this family; an error names the first key
    /// that differs from them.
    pub fn from_metadata(metadata: &Metadata) -> Result<Self> {
        let d = NEMO_95B;
        require_architecture(metadata, ARCHITECTURE)?;
        let counts = [
            ("block_count", d.layers),
            ("embedding_length", d.hidden),
            ("vocab_size", d.vocabulary),
            ("hyper_connection.count", d.streams),
            ("ssm.group_count", d.gdp_heads),
            ("ssm.state_size", d.gdp_key),
            ("ssm.inner_size", d.gdp_width()),
            ("ssm.conv_kernel", d.conv_taps),
            ("attention.head_count", d.query_heads),
            ("attention.key_length", d.head),
            ("attention.indexer.head_count", d.indexer_heads),
            ("attention.indexer.key_length", d.indexer_head),
            ("attention.indexer.top_k", d.selected_keys),
            ("expert_count", d.experts),
            ("expert_used_count", d.experts_used),
            ("moe_latent_size", d.latent),
        ]
        .map(|(key, count)| (key, u64::from(count)));
        require_counts(metadata, ARCHITECTURE, &counts)?;
        for (key, want) in [
            ("attention.layer_norm_rms_epsilon", d.norm_epsilon),
            ("attention.layer_norm_epsilon", d.layer_norm_epsilon),
            ("expert_weights_scale", d.routed_scale),
        ] {
            require_float(metadata, ARCHITECTURE, key, want)?;
        }
        d.check_layers(metadata)?;
        Ok(d)
    }

    /// The arrays of a width a layer, zero where the layer has no such block.
    fn check_layers(&self, metadata: &Metadata) -> Result<()> {
        let width = |kind, width| {
            move |layer: LayerKind| {
                if layer.feed_forward == Some(kind) {
                    width
                } else {
                    0
                }
            }
        };
        let dense = width(FeedForward::Dense, self.mlp);
        let experts = width(FeedForward::Experts, self.expert_width);
        let attention = |layer: LayerKind| u32::from(layer.mixer == Mixer::SparseAttention);
        self.check_array(metadata, "feed_forward_length", dense)?;
        self.check_array(metadata, "expert_feed_forward_length", experts)?;
        self.check_array(metadata, "attention.head_count_kv", attention)
    }

    fn check_array(
        &self,
        metadata: &Metadata,
        key: &str,
        want: impl Fn(LayerKind) -> u32,
    ) -> Result<()> {
        let key = format!("{ARCHITECTURE}.{key}");
        let found = metadata.get(&key).and_then(Value::as_array);
        let want: Vec<_> = self.layer_kinds().into_iter().map(want).collect();
        let wanted = want.iter().map(|&count| Some(u64::from(count)));
        if !found.is_some_and(|found| found.iter().map(Value::as_u64).eq(wanted)) {
            return Err(mismatch(&key, format!("{want:?}"), found));
        }
        Ok(())
    }

    /// Its drafts count mixers and networks as layers.
    pub fn sizes(&self) -> TargetSizes {
        TargetSizes {
            layers: PATTERN.len() as u32,
            taps: Taps::Inputs,
            hidden: self.hidden,
            vocabulary: self.vocabulary,
        }
    }

    /// What each layer is made of.
    pub fn layer_kinds(&self) -> Vec<LayerKind> {
        let mut kinds: Vec<LayerKind> = Vec::new();
        for block in PATTERN.chars() {
            let mixer = |mixer| LayerKind {
                mixer,
                feed_forward: None,
            };
            let last = kinds.last_mut();
            match (block, last) {
                ('M', _) => kinds.push(mixer(Mixer::Gdp)),
                ('*', _) => kinds.push(mixer(Mixer::SparseAttention)),
                ('-', Some(layer)) => layer.feed_forward = Some(FeedForward::Dense),
                (_, Some(layer)) => layer.feed_forward = Some(FeedForward::Experts),
                (_, None) => unreachable!("the pattern begins with a mixer"),
            }
        }
        kinds
    }

    /// The mixers and networks before each layer, and before the head.
    pub fn block_places(&self) -> Vec<u32> {
        let mut places = vec![0];
        for kind in self.layer_kinds() {
            let blocks = 1 + u32::from(kind.feed_forward.is_some());
            places.push(places[places.len() - 1] + blocks);
        }
        places
    }

    /// Columns of the queries of a GDP row, and of each of its keys.
    pub fn gdp_key_width(&self) -> u32 {
        self.gdp_heads * self.gdp_key
    }

    /// Columns of a GDP row's output, of its gate and of each of its values.
    pub fn gdp_width(&self) -> u32 {
        self.gdp_heads * self.gdp_value
    }

    /// Columns the convolution mixes: the queries, the keys, the values.
    pub fn gdp_mixed(&self) -> u32 {
        self.gdp_key_width() + self.gdp_writes * (self.gdp_key_width() + self.gdp_width())
    }

    /// Columns of the attention's queries.
    pub fn attention_width(&self) -> u32 {
        self.query_heads * self.head
    }

    pub fn indexer_width(&self) -> u32 {
        self.indexer_heads * self.indexer_head
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{Entry, metadata};

    /// What the converter writes of the 95B.
    fn entries() -> Vec<(&'static str, Entry)> {
        let kinds = NEMO_95B.layer_kinds();
        let array = |of: &dyn Fn(&LayerKind) -> i32| Entry::Counts(kinds.iter().map(of).collect());
        let is = |layer: &LayerKind, kind| i32::from(layer.feed_forward == Some(kind));
        vec![
            ("general.architecture", Entry::Text("nemochonk")),
            ("nemochonk.block_count", Entry::U32(40)),
            ("nemochonk.embedding_length", Entry::U32(3072)),
            ("nemochonk.vocab_size", Entry::U32(262_144)),
            ("nemochonk.hyper_connection.count", Entry::U32(3)),
            ("nemochonk.ssm.group_count", Entry::U32(24)),
            ("nemochonk.ssm.state_size", Entry::U32(128)),
            ("nemochonk.ssm.inner_size", Entry::U32(1536)),
            ("nemochonk.ssm.conv_kernel", Entry::U32(4)),
            ("nemochonk.attention.head_count", Entry::U32(16)),
            ("nemochonk.attention.key_length", Entry::U32(256)),
            ("nemochonk.attention.indexer.head_count", Entry::U32(4)),
            ("nemochonk.attention.indexer.key_length", Entry::U32(128)),
            ("nemochonk.attention.indexer.top_k", Entry::U32(2048)),
            ("nemochonk.expert_count", Entry::U32(512)),
            ("nemochonk.expert_used_count", Entry::U32(10)),
            ("nemochonk.moe_latent_size", Entry::U32(768)),
            (
                "nemochonk.attention.layer_norm_rms_epsilon",
                Entry::F32(1e-5),
            ),
            ("nemochonk.attention.layer_norm_epsilon", Entry::F32(1e-6)),
            ("nemochonk.expert_weights_scale", Entry::F32(3.16)),
            (
                "nemochonk.feed_forward_length",
                array(&|layer| 12_288 * is(layer, FeedForward::Dense)),
            ),
            (
                "nemochonk.expert_feed_forward_length",
                array(&|layer| 4096 * is(layer, FeedForward::Experts)),
            ),
            (
                "nemochonk.attention.head_count_kv",
                array(&|layer| i32::from(layer.mixer == Mixer::SparseAttention)),
            ),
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
    fn the_converters_metadata_is_the_95bs() {
        let read = Dimensions::from_metadata(&metadata(&entries())).unwrap();
        assert_eq!(read, NEMO_95B);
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
                Entry::Counts(values) => values[4] += 1,
                other => unreachable!("{other:?}"),
            }
            assert_eq!(refused(&entries), key);
        }
    }

    #[test]
    fn the_pattern_gives_forty_layers() {
        let kinds = NEMO_95B.layer_kinds();
        assert_eq!(kinds.len(), NEMO_95B.layers as usize);
        let at = |wanted: fn(&LayerKind) -> bool| -> Vec<usize> {
            (0..kinds.len()).filter(|&i| wanted(&kinds[i])).collect()
        };
        let attention = at(|k| k.mixer == Mixer::SparseAttention);
        assert_eq!(attention, [3, 7, 12, 17, 22, 27, 32, 36]);
        let dense = at(|k| k.feed_forward == Some(FeedForward::Dense));
        assert_eq!(dense, [0, 1, 38, 39]);
        // The mixers right before an attention have nothing after them.
        let none = at(|k| k.feed_forward.is_none());
        assert_eq!(none, [2, 6, 11, 16, 21, 26, 31, 35]);
    }

    #[test]
    fn the_blocks_before_a_layer_are_the_patterns() {
        let places = NEMO_95B.block_places();
        assert_eq!(places.len(), 41);
        assert_eq!(places[40] as usize, PATTERN.len());
        for (place, layer) in places.iter().zip(NEMO_95B.layer_kinds()) {
            let mixer = PATTERN.as_bytes()[*place as usize];
            assert_eq!(mixer == b'M', layer.mixer == Mixer::Gdp, "{place}");
        }
    }

    #[test]
    fn derived_widths_match_the_tensor_shapes() {
        let d = NEMO_95B;
        assert_eq!((d.gdp_key_width(), d.gdp_width()), (3072, 1536));
        assert_eq!(d.gdp_mixed(), 16_896);
        assert_eq!((d.attention_width(), d.indexer_width()), (4096, 512));
    }
}
