//! A draft's dimensions, from the `config.json` beside its weights.

use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::ops::{
    CANDIDATES, CONV_GROUP, CONV_TAPS, DRAFT_HEAD, DRAFT_HEADS, DRAFT_KV_HEADS, DRAFT_ROWS,
    DRAFT_WINDOW, SELECTOR_RANK,
};
use crate::target::TargetSizes;
use crate::{ModelError, Result};

const ARCHITECTURE: &str = "DFlash2DraftModel";

#[derive(Clone, Debug, PartialEq)]
pub struct DraftDimensions {
    pub layers: u32,
    pub hidden: u32,
    pub vocabulary: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head: u32,
    pub mlp_width: u32,
    pub norm_epsilon: f32,
    pub rope_theta: f32,
    /// Tokens the attention looks back on.
    pub window: u32,
    /// Rows of a proposal: the last token and those proposed after it.
    pub block: u32,
    /// Target layers whose output the draft reads, in order.
    pub captured_layers: Vec<u32>,
    /// Token whose embedding stands for a token to propose.
    pub mask_token: u32,
    pub conv_taps: u32,
    pub conv_group: u32,
    pub selector_rank: u32,
    pub selector_tokens: u32,
}

impl DraftDimensions {
    /// The dimensions of the draft in `folder`, which must fit the target's.
    pub fn read(folder: &Path, target: TargetSizes) -> Result<Self> {
        let path = folder.join("config.json");
        let unreadable = |error: String| {
            ModelError::Unsupported(format!("cannot read {}: {error}", path.display()))
        };
        let text = fs::read_to_string(&path).map_err(|e| unreadable(e.to_string()))?;
        let config = serde_json::from_str(&text).map_err(|e| unreadable(e.to_string()))?;
        Self::from_config(&config, target)
    }

    /// The inverse frequency of each rotated pair of a head.
    pub fn inverse_frequencies(&self) -> Vec<f32> {
        let pairs = self.head / 2;
        let frequency = |pair| self.rope_theta.powf(-(pair as f32) / pairs as f32);
        (0..pairs).map(frequency).collect()
    }

    fn from_config(config: &Value, target: TargetSizes) -> Result<Self> {
        let draft = &config["dflash_config"];
        let dims = Self {
            layers: number(config, "num_hidden_layers")?,
            hidden: number(config, "hidden_size")?,
            vocabulary: number(config, "vocab_size")?,
            heads: number(config, "num_attention_heads")?,
            kv_heads: number(config, "num_key_value_heads")?,
            head: number(config, "head_dim")?,
            mlp_width: number(config, "intermediate_size")?,
            norm_epsilon: real(config, "rms_norm_eps")?,
            rope_theta: real(config, "rope_theta")?,
            window: number(config, "sliding_window")?,
            block: number(draft, "block_size")?,
            captured_layers: captured_layers(draft)?,
            mask_token: number(draft, "mask_token_id")?,
            conv_taps: number(draft, "conv_kernel_size")?,
            conv_group: number(draft, "conv_group_size")?,
            selector_rank: number(draft, "selector_rank")?,
            selector_tokens: number(draft, "selector_top_k")?,
        };
        let expect = |key: &str, holds: bool, found: &Value| {
            let error = || unexpected(key, "what the kernels compute", found);
            holds.then_some(()).ok_or_else(error)
        };
        let architectures = &config["architectures"];
        expect(
            "architectures",
            architectures[0] == ARCHITECTURE,
            architectures,
        )?;
        for (key, wanted) in [
            ("hidden_act", Value::from("silu")),
            ("attention_bias", Value::from(false)),
            ("is_causal", Value::from(true)),
        ] {
            expect(key, config[key] == wanted, &config[key])?;
        }
        let multiplier = &draft["output_multiplier"];
        expect("output_multiplier", *multiplier == 1.0, multiplier)?;
        let capping = &draft["final_logit_softcapping"];
        expect("final_logit_softcapping", capping.is_null(), capping)?;
        dims.fits(target)?;
        dims.fits_kernels()?;
        Ok(dims)
    }

    fn fits_kernels(&self) -> Result<()> {
        for (what, value, wanted) in [
            ("heads", self.heads, DRAFT_HEADS),
            ("KV heads", self.kv_heads, DRAFT_KV_HEADS),
            ("head width", self.head, DRAFT_HEAD),
            ("window", self.window, DRAFT_WINDOW),
            ("block", self.block, DRAFT_ROWS),
            ("convolution taps", self.conv_taps, CONV_TAPS),
            ("convolution group", self.conv_group, CONV_GROUP),
            ("selector rank", self.selector_rank, SELECTOR_RANK),
            ("selector tokens", self.selector_tokens, CANDIDATES),
        ] {
            if value != wanted {
                let shape = format!("a draft of {what} {value}: the kernels take {wanted}");
                return Err(ModelError::Unsupported(shape));
            }
        }
        Ok(())
    }

    fn fits(&self, target: TargetSizes) -> Result<()> {
        let fits = self.hidden == target.hidden
            && self.vocabulary == target.vocabulary
            && self.mask_token < target.vocabulary
            && self.captured_layers.iter().all(|&l| l < target.layers)
            && self.captured_layers.is_sorted_by(|a, b| a < b);
        fits.then_some(()).ok_or_else(|| {
            ModelError::Unsupported("the draft was made for another model".to_owned())
        })
    }
}

fn captured_layers(draft: &Value) -> Result<Vec<u32>> {
    let key = "target_layer_ids";
    let layers = draft[key].as_array().filter(|layers| !layers.is_empty());
    layers
        .and_then(|layers| layers.iter().map(small).collect())
        .ok_or_else(|| unexpected(key, "a list of layers", &draft[key]))
}

fn number(fields: &Value, key: &str) -> Result<u32> {
    small(&fields[key])
        .filter(|&number| number > 0)
        .ok_or_else(|| unexpected(key, "a positive number", &fields[key]))
}

fn small(value: &Value) -> Option<u32> {
    value.as_u64()?.try_into().ok()
}

fn real(fields: &Value, key: &str) -> Result<f32> {
    let value = fields[key].as_f64().map(|value| value as f32);
    value
        .filter(|value| value.is_finite() && *value > 0.0)
        .ok_or_else(|| unexpected(key, "a positive number", &fields[key]))
}

fn unexpected(key: &str, expected: &str, found: &Value) -> ModelError {
    ModelError::Metadata {
        key: key.to_owned(),
        expected: expected.to_owned(),
        found: found.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::qwen4::dimensions::QWEN4_35B;

    fn config() -> Value {
        json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 2048, "vocab_size": 248_320, "num_hidden_layers": 5,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128,
            "intermediate_size": 6144, "rms_norm_eps": 1e-6, "rope_theta": 10_000_000,
            "sliding_window": 2048, "hidden_act": "silu", "attention_bias": false,
            "is_causal": true,
            "dflash_config": {
                "block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35],
                "mask_token_id": 248_077, "conv_kernel_size": 2, "conv_group_size": 16,
                "selector_rank": 256, "selector_top_k": 16, "output_multiplier": 1.0,
                "final_logit_softcapping": null,
            },
        })
    }

    #[test]
    fn a_config_gives_the_dimensions() {
        let dims = DraftDimensions::from_config(&config(), QWEN4_35B.sizes()).unwrap();
        assert_eq!((dims.layers, dims.block, dims.window), (5, 8, 2048));
        assert_eq!(dims.captured_layers, [19, 23, 27, 31, 35]);
        assert_eq!((dims.rope_theta, dims.norm_epsilon), (1e7, 1e-6));
    }

    #[test]
    fn a_draft_the_engine_cannot_run_is_refused() {
        for (at, value) in [
            ("/architectures/0", json!("DFlashDraftModel")),
            ("/hidden_size", json!(4096)),
            ("/vocab_size", json!(151_936)),
            ("/num_hidden_layers", json!(0)),
            ("/hidden_act", json!("gelu")),
            ("/is_causal", json!(false)),
            ("/rms_norm_eps", Value::Null),
            ("/num_attention_heads", json!(32)),
            ("/sliding_window", json!(4096)),
            ("/dflash_config/block_size", json!("8")),
            ("/dflash_config/block_size", json!(16)),
            ("/dflash_config/conv_group_size", json!(32)),
            ("/dflash_config/target_layer_ids", json!([19, 23, 40])),
            ("/dflash_config/target_layer_ids", json!([23, 19])),
            ("/dflash_config/target_layer_ids", json!([])),
            ("/dflash_config/mask_token_id", json!(248_320)),
            ("/dflash_config/output_multiplier", json!(0.5)),
            ("/dflash_config/final_logit_softcapping", json!(30.0)),
        ] {
            let mut config = config();
            *config.pointer_mut(at).expect(at) = value;
            let read = DraftDimensions::from_config(&config, QWEN4_35B.sizes());
            assert!(read.is_err(), "{at}");
        }
    }
}
