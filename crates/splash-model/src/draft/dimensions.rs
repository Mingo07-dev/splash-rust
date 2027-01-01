//! A draft's dimensions, from the `config.json` beside its weights.

use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::fractional::FRACTIONAL_GROUP;
use crate::nvfp4::NVFP4_GROUP;
use crate::ops::{
    CANDIDATES, CONV_GROUP, CONV_TAPS, DRAFT_HEAD, DRAFT_ROWS, DRAFT_WINDOW, DraftHeads,
    NormEpsilon, SELECTOR_RANK,
};
use crate::target::{Taps, TargetSizes};
use crate::{ModelError, Result};

const ARCHITECTURE: &str = "DFlash2DraftModel";

/// How a draft's file holds the projections of its attention, its MLPs and its
/// context. Those of its convolutions and its selector are bf16 always.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoredProjections {
    Bf16,
    /// Meta's packed INT4 ([`crate::fractional`]).
    FractionalQ4,
    /// NVFP4 of NVIDIA's Model Optimizer ([`crate::nvfp4`]).
    Nvfp4,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DraftDimensions {
    pub layers: u32,
    pub hidden: u32,
    pub vocabulary: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head: u32,
    pub mlp_width: u32,
    pub norm_epsilon: NormEpsilon,
    pub rope_theta: f32,
    /// Tokens the attention looks back on.
    pub window: u32,
    /// Whether a row of a proposal attends only those of it up to its own.
    pub causal: bool,
    /// The rows of a proposal the draft was trained on, the last token and those
    /// proposed after it: [`DRAFT_ROWS`] of them are run.
    pub block: u32,
    /// Target layers whose output the draft reads, in order.
    pub captured_layers: Vec<u32>,
    /// Token whose embedding stands for a token to propose.
    pub mask_token: u32,
    pub conv_taps: u32,
    pub conv_group: u32,
    pub selector_rank: u32,
    pub selector_tokens: u32,
    pub projections: StoredProjections,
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

    pub fn attention(&self) -> DraftHeads {
        DraftHeads {
            query: self.heads,
            kv: self.kv_heads,
            causal: self.causal,
            epsilon: self.norm_epsilon,
        }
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
            norm_epsilon: norm_epsilon(config)?,
            rope_theta: rope_theta(config)?,
            window: number(config, "sliding_window")?,
            causal: flag(config, "is_causal")?,
            block: number(draft, "block_size")?,
            captured_layers: captured_layers(draft)?,
            mask_token: number(draft, "mask_token_id")?,
            conv_taps: number(draft, "conv_kernel_size")?,
            conv_group: number(draft, "conv_group_size")?,
            selector_rank: number(draft, "selector_rank")?,
            selector_tokens: number(draft, "selector_top_k")?,
            projections: stored_projections(config)?,
        };
        expect(config, "architectures", |v| v[0] == ARCHITECTURE)?;
        expect(config, "hidden_act", |v| v == "silu")?;
        expect(config, "attention_bias", |v| v == false)?;
        // Not every config has these.
        let stated = |fields: &Value, key, holds: &dyn Fn(&Value) -> bool| {
            expect(fields, key, |v| v.is_null() || holds(v))
        };
        stated(config, "num_target_layers", &|v| *v == target.layers)?;
        stated(config, "tie_word_embeddings", &|v| v == false)?;
        stated(config, "use_sliding_window", &|v| v == true)?;
        stated(config, "layer_types", &all_sliding)?;
        stated(config, "draft_vocab_size", &|v| *v == target.vocabulary)?;
        for rotation in [config, &config["rope_parameters"]] {
            stated(rotation, "partial_rotary_factor", &|v| *v == 1.0)?;
        }
        expect(draft, "tap_mode", |v| match target.taps {
            Taps::Outputs => v.is_null(),
            Taps::Inputs => v == "readout",
        })?;
        stated(draft, "attention_mode", &|v| v == "gqa")?;
        stated(draft, "input_embedding_scale", &|v| *v == 1.0)?;
        stated(draft, "output_multiplier", &|v| *v == 1.0)?;
        stated(draft, "final_logit_softcapping", &Value::is_null)?;
        stated(draft, "valid_vocab_size", &|v| *v == target.vocabulary)?;
        dims.fits(target)?;
        dims.fits_kernels()?;
        Ok(dims)
    }

    fn fits_kernels(&self) -> Result<()> {
        self.attention().check()?;
        for (what, value, wanted) in [
            ("head width", self.head, DRAFT_HEAD),
            ("window", self.window, DRAFT_WINDOW),
            ("block", self.block.min(DRAFT_ROWS), DRAFT_ROWS),
            ("convolution taps", self.conv_taps, CONV_TAPS),
            ("convolution group", self.conv_group, CONV_GROUP),
            ("selector rank", self.selector_rank, SELECTOR_RANK),
            // It may choose among fewer than it was trained on.
            (
                "selector tokens",
                self.selector_tokens.min(CANDIDATES),
                CANDIDATES,
            ),
        ] {
            if value != wanted {
                let shape = format!("a draft of {what} {value}: the kernels take {wanted}");
                return Err(ModelError::Unsupported(shape));
            }
        }
        Ok(())
    }

    fn fits(&self, target: TargetSizes) -> Result<()> {
        let taps = match target.taps {
            Taps::Outputs => target.layers,
            Taps::Inputs => target.layers + 1,
        };
        let fits = self.hidden == target.hidden
            && self.vocabulary == target.vocabulary
            && self.mask_token < target.vocabulary
            && self.captured_layers.iter().all(|&l| l < taps)
            && self.captured_layers.is_sorted_by(|a, b| a < b);
        fits.then_some(()).ok_or_else(|| {
            ModelError::Unsupported("the draft was made for another model".to_owned())
        })
    }
}

/// Whether every layer of `types` attends the window alone.
fn all_sliding(types: &Value) -> bool {
    let types = types.as_array();
    types.is_some_and(|types| types.iter().all(|t| t == "sliding_attention"))
}

fn stored_projections(config: &Value) -> Result<StoredProjections> {
    let quantization = &config["quantization_config"];
    if quantization.is_null() {
        return Ok(StoredProjections::Bf16);
    }
    if quantization["quant_method"] == "modelopt" {
        expect(quantization, "quant_algo", |v| v == "W4A16_NVFP4")?;
        expect(quantization, "group_size", |v| *v == NVFP4_GROUP)?;
        return Ok(StoredProjections::Nvfp4);
    }
    expect(quantization, "quant_method", |v| v == "fractional_q4")?;
    expect(quantization, "format", |v| v == "packed")?;
    expect(quantization, "bits", |v| *v == 4)?;
    expect(quantization, "group_size", |v| *v == FRACTIONAL_GROUP)?;
    Ok(StoredProjections::FractionalQ4)
}

fn norm_epsilon(config: &Value) -> Result<NormEpsilon> {
    let key = "rms_norm_eps";
    let epsilon = config[key].as_f64().and_then(NormEpsilon::of);
    epsilon.ok_or_else(|| unexpected(key, "1e-6 or 1e-5", &config[key]))
}

/// The base of the rotary frequencies, which newer configs hold among others of
/// the rotation.
fn rope_theta(config: &Value) -> Result<f32> {
    let rope = &config["rope_parameters"];
    if rope.is_null() {
        return real(config, "rope_theta");
    }
    expect(rope, "rope_type", |v| v == "default")?;
    real(rope, "rope_theta")
}

fn captured_layers(draft: &Value) -> Result<Vec<u32>> {
    let key = "target_layer_ids";
    let layers = draft[key].as_array().filter(|layers| !layers.is_empty());
    layers
        .and_then(|layers| layers.iter().map(small).collect())
        .ok_or_else(|| unexpected(key, "a list of layers", &draft[key]))
}

/// Refuses a config whose `key` is not what the kernels compute.
fn expect(fields: &Value, key: &str, holds: impl Fn(&Value) -> bool) -> Result<()> {
    let found = &fields[key];
    let error = || unexpected(key, "what the kernels compute", found);
    holds(found).then_some(()).ok_or_else(error)
}

fn flag(fields: &Value, key: &str) -> Result<bool> {
    let error = || unexpected(key, "true or false", &fields[key]);
    fields[key].as_bool().ok_or_else(error)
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
    use crate::glimmer::dimensions::GLIMMER_30B;
    use crate::nemochonk::dimensions::NEMO_95B;
    use crate::qwen4::dimensions::QWEN4_35B;

    fn config() -> Value {
        json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 2048, "vocab_size": 248_320, "num_hidden_layers": 5,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128,
            "intermediate_size": 6144, "rms_norm_eps": 1e-6, "rope_theta": 10_000_000,
            "sliding_window": 2048, "hidden_act": "silu", "attention_bias": false,
            "is_causal": true, "draft_vocab_size": 248_320, "partial_rotary_factor": 1.0,
            "dflash_config": {
                "block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35],
                "mask_token_id": 248_077, "conv_kernel_size": 2, "conv_group_size": 16,
                "selector_rank": 256, "selector_top_k": 16, "output_multiplier": 1.0,
                "tap_mode": null,
                "final_logit_softcapping": null, "attention_mode": "gqa",
                "input_embedding_scale": 1.0, "valid_vocab_size": 248_320,
            },
        })
    }

    fn glimmer_config() -> Value {
        json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 6656, "vocab_size": 202_048, "num_hidden_layers": 5,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
            "intermediate_size": 19968, "rms_norm_eps": 1e-5,
            "rope_parameters": {
                "rope_theta": 500_000.0, "rope_type": "default", "partial_rotary_factor": 1.0,
            },
            "sliding_window": 2048, "use_sliding_window": true, "hidden_act": "silu",
            "attention_bias": false, "is_causal": false, "tie_word_embeddings": false,
            "num_target_layers": 52, "layer_types": vec!["sliding_attention"; 5],
            "dflash_config": {
                "block_size": 16, "target_layer_ids": [1, 13, 25, 37, 49],
                "mask_token_id": 201_818, "conv_kernel_size": 2, "conv_group_size": 16,
                "selector_rank": 256, "selector_top_k": 16,
            },
            "quantization_config": {
                "quant_method": "fractional_q4", "bits": 4, "group_size": 256,
                "format": "packed",
            },
        })
    }

    fn nemochonk_config() -> Value {
        json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 3072, "vocab_size": 262_144, "num_hidden_layers": 5,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128,
            "intermediate_size": 6144, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "sliding_window": 2048, "use_sliding_window": true, "hidden_act": "silu",
            "attention_bias": false, "is_causal": true, "tie_word_embeddings": false,
            "num_target_layers": 72,
            "dflash_config": {
                "block_size": 16, "target_layer_ids": [5, 21, 39, 57, 72],
                "tap_mode": "readout", "mask_token_id": 999, "conv_kernel_size": 2,
                "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 32,
            },
        })
    }

    #[test]
    fn a_config_gives_the_dimensions() {
        let dims = DraftDimensions::from_config(&config(), QWEN4_35B.sizes()).unwrap();
        assert_eq!((dims.layers, dims.block, dims.window), (5, 8, 2048));
        assert_eq!(dims.captured_layers, [19, 23, 27, 31, 35]);
        assert_eq!((dims.rope_theta, dims.norm_epsilon), (1e7, NormEpsilon::E6));
        assert!(dims.causal && dims.projections == StoredProjections::Bf16);

        let dims = DraftDimensions::from_config(&glimmer_config(), GLIMMER_30B.sizes()).unwrap();
        assert_eq!((dims.layers, dims.block, dims.window), (5, 16, 2048));
        assert_eq!(
            (dims.heads, dims.kv_heads, dims.mask_token),
            (32, 8, 201_818)
        );
        assert_eq!((dims.rope_theta, dims.norm_epsilon), (5e5, NormEpsilon::E5));
        assert!(!dims.causal && dims.projections == StoredProjections::FractionalQ4);
    }

    #[test]
    fn model_optimizers_projections_are_nvfp4_of_float_activations() {
        let stored = |algorithm: &str, group: u32| {
            let quantization = json!({
                "quant_method": "modelopt", "quant_algo": algorithm, "group_size": group,
            });
            let sizes = GLIMMER_30B.sizes();
            changed(
                glimmer_config(),
                "/quantization_config",
                quantization,
                sizes,
            )
        };
        let dims = stored("W4A16_NVFP4", 16).unwrap();
        assert_eq!(dims.projections, StoredProjections::Nvfp4);
        assert!(stored("W4A16_NVFP4", 32).is_err());
        assert!(stored("NVFP4", 16).is_err());
    }

    #[test]
    fn nemochonks_draft_reads_what_its_blocks_take() {
        let sizes = NEMO_95B.sizes();
        let dims = DraftDimensions::from_config(&nemochonk_config(), sizes).unwrap();
        assert_eq!(dims.captured_layers, [5, 21, 39, 57, 72]);
        assert_eq!((dims.block, dims.selector_tokens), (16, 32));
        assert_eq!((dims.rope_theta, dims.mask_token), (1e4, 999));
        for (at, value) in [
            ("/dflash_config/tap_mode", Value::Null),
            ("/dflash_config/tap_mode", json!("block_readout")),
            ("/dflash_config/target_layer_ids", json!([5, 73])),
            ("/dflash_config/selector_top_k", json!(8)),
            ("/num_target_layers", json!(40)),
        ] {
            assert!(
                changed(nemochonk_config(), at, value, sizes).is_err(),
                "{at}"
            );
        }
        let readouts = changed(
            config(),
            "/dflash_config/tap_mode",
            json!("readout"),
            QWEN4_35B.sizes(),
        );
        assert!(readouts.is_err());
    }

    #[test]
    fn a_draft_the_engine_cannot_run_is_refused() {
        for (at, value) in [
            ("/architectures/0", json!("DFlashDraftModel")),
            ("/hidden_size", json!(4096)),
            ("/vocab_size", json!(151_936)),
            ("/num_hidden_layers", json!(0)),
            ("/hidden_act", json!("gelu")),
            ("/is_causal", Value::Null),
            ("/rms_norm_eps", Value::Null),
            ("/rms_norm_eps", json!(1e-5)),
            ("/rms_norm_eps", json!(1e-8)),
            ("/rope_theta", json!(0)),
            ("/num_attention_heads", json!(32)),
            ("/sliding_window", json!(4096)),
            ("/dflash_config/block_size", json!("8")),
            ("/dflash_config/block_size", json!(7)),
            ("/dflash_config/conv_group_size", json!(32)),
            ("/dflash_config/target_layer_ids", json!([19, 23, 40])),
            ("/dflash_config/target_layer_ids", json!([23, 19])),
            ("/dflash_config/target_layer_ids", json!([])),
            ("/dflash_config/mask_token_id", json!(248_320)),
            ("/dflash_config/output_multiplier", json!(0.5)),
            ("/dflash_config/final_logit_softcapping", json!(30.0)),
            ("/dflash_config/attention_mode", json!("mha")),
            ("/dflash_config/input_embedding_scale", json!(2.0)),
            ("/dflash_config/valid_vocab_size", json!(248_000)),
            ("/draft_vocab_size", json!(32_000)),
            ("/partial_rotary_factor", json!(0.5)),
        ] {
            assert!(
                changed(config(), at, value, QWEN4_35B.sizes()).is_err(),
                "{at}"
            );
        }
        for (at, value) in [
            ("/num_target_layers", json!(40)),
            ("/tie_word_embeddings", json!(true)),
            ("/use_sliding_window", json!(false)),
            ("/layer_types/3", json!("full_attention")),
            ("/layer_types", json!("sliding_attention")),
            ("/rope_parameters/rope_type", json!("yarn")),
            ("/rope_parameters/rope_theta", Value::Null),
            ("/rope_parameters/partial_rotary_factor", json!(0.5)),
            ("/num_key_value_heads", json!(4)),
            ("/quantization_config/quant_method", json!("gptq")),
            ("/quantization_config/bits", json!(8)),
            ("/quantization_config/group_size", json!(128)),
            ("/quantization_config/format", json!("float")),
        ] {
            let sizes = GLIMMER_30B.sizes();
            assert!(changed(glimmer_config(), at, value, sizes).is_err(), "{at}");
        }
    }

    #[test]
    fn a_draft_of_another_family_is_refused() {
        for (config, target) in [
            (config(), GLIMMER_30B.sizes()),
            (glimmer_config(), QWEN4_35B.sizes()),
        ] {
            assert!(DraftDimensions::from_config(&config, target).is_err());
        }
    }

    /// The dimensions of a `config` with another `value` at one place.
    fn changed(
        mut config: Value,
        at: &str,
        value: Value,
        target: TargetSizes,
    ) -> Result<DraftDimensions> {
        *config.pointer_mut(at).expect(at) = value;
        DraftDimensions::from_config(&config, target)
    }
}
