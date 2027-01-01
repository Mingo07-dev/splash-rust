//! The family's checkpoint as Meta publishes it in NVFP4: safetensors that
//! NVIDIA's Model Optimizer wrote, with the config and the tokenizer beside them.
//! Only its text model, whose activations stay 16-bit floats.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/model/MuseGlimmerSafetensors.cpp (Apache-2.0; see NOTICE). Changes:
//! the gate rows of each query head follow its query rows, as in the GGUF's
//! weights; the config and the tokenizer are read as a GGUF's metadata.

use std::fs;
use std::path::Path;

use serde_json::Value as Json;
use splash_gguf::{Metadata, Value, ValueType};
use splash_metal::Device;
use splash_tokenizer::{
    PreTokenizer, TOKEN_TYPE_CONTROL, TOKEN_TYPE_NORMAL, TOKEN_TYPE_USER_DEFINED,
};

use super::Dimensions;
use super::dimensions::ARCHITECTURE;
use super::weights::{AttentionWeights, HeadWeights, LayerWeights, scaled_norm};
use crate::float::bf16_to_f32;
use crate::nvfp4::{self, NVFP4_GROUP, Nvfp4Weights};
use crate::planes::{Floats, MlpWeights, Planes, RowRange};
use crate::quant::NVFP4;
use crate::safetensors::{Dtype, Safetensors};
use crate::{ModelError, Result};

const TEXT_MODEL: &str = "model.language_model";
const HEAD: &str = "lm_head";

pub struct Checkpoint {
    files: Safetensors,
    /// What a GGUF of the model states.
    pub metadata: Metadata,
    /// What the normalized queries are scaled by; the keys are not.
    query_scale: f32,
}

impl Checkpoint {
    /// The checkpoint in `folder`.
    pub fn open(folder: impl AsRef<Path>) -> Result<Self> {
        let folder = folder.as_ref();
        let read = |name: &str| {
            let path = folder.join(name);
            let unreadable =
                |error| unsupported(format!("cannot read {}: {error}", path.display()));
            fs::read_to_string(&path).map_err(unreadable)
        };
        let json = |name: &str| {
            let malformed = |error| unsupported(format!("{name}: {error}"));
            serde_json::from_str::<Json>(&read(name)?).map_err(malformed)
        };
        let config = json("config.json")?;
        check_quantization(&config["quantization_config"])?;
        let text = &config["text_config"];
        let mut entries = text_entries(text)?;
        entries.extend(tokenizer_entries(&json("tokenizer.json")?, text)?);
        let template = Value::String(read("chat_template.jinja")?);
        entries.push(("tokenizer.chat_template".to_owned(), template));
        Ok(Self {
            files: Safetensors::open(folder)?,
            metadata: Metadata::from_entries(entries)?,
            query_scale: real(text, "qk_scale_factor")? as f32,
        })
    }

    pub(super) fn embedding(&self, dims: &Dimensions) -> Result<Nvfp4Weights<'_>> {
        let name = format!("{TEXT_MODEL}.embed_tokens");
        nvfp4::module(&self.files, &name, [dims.vocabulary, dims.hidden])
    }

    pub(super) fn head(&self, device: &Device, dims: &Dimensions) -> Result<HeadWeights> {
        let norm = self.floats(&format!("{TEXT_MODEL}.norm.weight"), dims.hidden)?;
        let head = [RowRange::whole(HEAD, dims.vocabulary)];
        Ok(HeadWeights {
            norm: scaled_norm(device, dims, norm)?,
            output: self.planes(device, &head, dims.hidden)?,
        })
    }

    pub(super) fn layer(
        &self,
        device: &Device,
        dims: &Dimensions,
        layer: u32,
    ) -> Result<LayerWeights> {
        let d = dims;
        let name = |part: &str| format!("{TEXT_MODEL}.layers.{layer}.{part}");
        // Stored as what they add to one.
        let norm = |part: &str| {
            let weights = self.floats(&name(&format!("{part}.weight")), d.hidden)?;
            let weights: Vec<f32> = weights.into_iter().map(|weight| 1.0 + weight).collect();
            Floats::row(device, &weights)
        };
        let planes = |part: &str, rows, columns| {
            self.planes(device, &[RowRange::whole(&name(part), rows)], columns)
        };
        let (width, kv_width) = (d.attention_width(), d.kv_width());
        let (query, gate) = (name("self_attn.q_proj"), name("self_attn.gate_proj"));
        let of_head = |module, head| RowRange::part(module, width, head, d.head);
        let heads = (0..width).step_by(d.head as usize);
        let query_gate: Vec<_> = heads
            .flat_map(|head| [of_head(&query, head), of_head(&gate, head)])
            .collect();
        let scale = |by: f32| Floats::row(device, &vec![by; d.head as usize]);
        Ok(LayerWeights {
            attention_norm: norm("input_layernorm")?,
            attention: AttentionWeights {
                query_gate: self.planes(device, &query_gate, d.hidden)?,
                key: planes("self_attn.k_proj", kv_width, d.hidden)?,
                value: planes("self_attn.v_proj", kv_width, d.hidden)?,
                query_norm: scale(self.query_scale)?,
                key_norm: scale(1.0)?,
                output: planes("self_attn.o_proj", d.hidden, width)?,
            },
            attention_post_norm: norm("post_attention_layernorm")?,
            mlp_norm: norm("pre_feedforward_layernorm")?,
            mlp: MlpWeights {
                gate: planes("mlp.gate_proj", d.mlp, d.hidden)?,
                up: planes("mlp.up_proj", d.mlp, d.hidden)?,
                down: planes("mlp.down_proj", d.hidden, d.mlp)?,
            },
            mlp_post_norm: norm("post_feedforward_layernorm")?,
        })
    }

    fn planes(&self, device: &Device, parts: &[RowRange<'_>], columns: u32) -> Result<Planes> {
        Planes::of_runs(device, &NVFP4, parts, columns, |run| {
            nvfp4::module_blocks(&self.files, run, columns)
        })
    }

    fn floats(&self, name: &str, width: u32) -> Result<Vec<f32>> {
        let bytes = self.files.bytes(name, &[width], Dtype::Bf16)?;
        let values = bytes.as_chunks().0.iter();
        Ok(values
            .map(|&b| bf16_to_f32(u16::from_le_bytes(b)))
            .collect())
    }
}

/// Refuses weights of the text model that are not NVFP4.
fn check_quantization(quantization: &Json) -> Result<()> {
    expect(quantization, "quant_method", |v| v == "modelopt")?;
    let modules = quantization["quantized_layers"].as_object();
    let modules = modules.into_iter().flatten();
    let text = |name: &str| name.starts_with(TEXT_MODEL) || name == HEAD;
    for (_, fields) in modules.filter(|(name, _)| text(name)) {
        expect(fields, "quant_algo", |v| v == "NVFP4" || v == "W4A16_NVFP4")?;
        expect(fields, "group_size", |v| *v == NVFP4_GROUP)?;
    }
    Ok(())
}

/// What a GGUF states of the text model.
fn text_entries(text: &Json) -> Result<Vec<(String, Value)>> {
    expect(text, "model_type", |v| v == "muse_glimmer_text")?;
    expect(text, "hidden_activation", |v| v == "silu")?;
    expect(text, "attention_bias", |v| v == false)?;
    expect(text, "tie_word_embeddings", |v| v == false)?;
    expect(text, "post_norm_eps", |v| *v == 1e-8)?;
    let rope = &text["rope_parameters"];
    expect(rope, "rope_type", |v| v == "default")?;
    let theta = &rope["rope_theta"];

    let kinds = text["layer_types"].as_array().into_iter().flatten();
    let slides: Vec<bool> = kinds.map(|kind| kind == "sliding_attention").collect();
    // Of each layer, 0 for no rotation.
    let rotations = slides.iter().map(|&slides| match slides {
        true => theta.as_f64(),
        false => Some(0.0),
    });
    expect(text, "layer_rope_theta", |v| {
        let stated = v.as_array().into_iter().flatten().map(Json::as_f64);
        stated.eq(rotations.clone())
    })?;

    let named = |key: &str| format!("{ARCHITECTURE}.{key}");
    let mut entries = vec![
        (
            "general.architecture".to_owned(),
            Value::String(ARCHITECTURE.to_owned()),
        ),
        (
            named("attention.sliding_window_pattern"),
            Value::Array {
                elem_type: ValueType::Bool,
                values: slides.into_iter().map(Value::Bool).collect(),
            },
        ),
    ];
    for (key, field) in [
        ("block_count", "num_hidden_layers"),
        ("embedding_length", "hidden_size"),
        ("feed_forward_length", "intermediate_size"),
        ("attention.head_count", "num_attention_heads"),
        ("attention.head_count_kv", "num_key_value_heads"),
        ("attention.key_length", "head_dim"),
        ("attention.value_length", "head_dim"),
        ("attention.sliding_window", "sliding_window"),
    ] {
        entries.push((named(key), Value::U32(count(text, field)?)));
    }
    for (key, fields, field) in [
        ("attention.layer_norm_rms_epsilon", text, "rms_norm_eps"),
        ("rope.freq_base", rope, "rope_theta"),
        ("logit_scale", text, "output_multiplier"),
        ("final_logit_softcapping", text, "final_logit_softcapping"),
    ] {
        entries.push((named(key), Value::F32(real(fields, field)? as f32)));
    }
    Ok(entries)
}

/// What a GGUF states of the tokenizer in a `tokenizer.json`.
fn tokenizer_entries(tokenizer: &Json, text: &Json) -> Result<Vec<(String, Value)>> {
    let model = &tokenizer["model"];
    expect(model, "type", |v| v == "BPE")?;
    expect(tokenizer, "normalizer", Json::is_null)?;
    let splits = tokenizer["pre_tokenizer"]["pretokenizers"].as_array();
    let pattern = splits.and_then(|splits| splits.first()?["pattern"]["Regex"].as_str());
    let pre = pattern.and_then(PreTokenizer::name_of).ok_or_else(|| {
        let found = pattern.unwrap_or("no regex");
        unsupported(format!("tokenizer.json splits text by {found}"))
    })?;

    let size = count(text, "vocab_size")? as usize;
    let mut tokens = vec![None; size];
    let mut put = |token: &str, id: Option<u64>, kind| -> Result<()> {
        let slot = id.and_then(|id| tokens.get_mut(usize::try_from(id).ok()?));
        let slot = slot.ok_or_else(|| unsupported(format!("token {token:?} is not of {size}")))?;
        *slot = Some((token.to_owned(), kind));
        Ok(())
    };
    for (token, id) in model["vocab"].as_object().into_iter().flatten() {
        put(token, id.as_u64(), TOKEN_TYPE_NORMAL)?;
    }
    for added in tokenizer["added_tokens"].as_array().into_iter().flatten() {
        let kind = match added["special"] == true {
            true => TOKEN_TYPE_CONTROL,
            false => TOKEN_TYPE_USER_DEFINED,
        };
        let token = added["content"].as_str().unwrap_or_default();
        put(token, added["id"].as_u64(), kind)?;
    }
    let tokens: Option<Vec<_>> = tokens.into_iter().collect();
    let tokens = tokens.ok_or_else(|| unsupported("tokenizer.json lacks tokens".to_owned()))?;
    let (tokens, kinds): (Vec<_>, Vec<_>) = tokens.into_iter().unzip();

    let merges = model["merges"].as_array().into_iter().flatten();
    let merge = |merge: &Json| match (merge.as_str(), merge[0].as_str(), merge[1].as_str()) {
        (Some(line), ..) => Ok(line.to_owned()),
        (None, Some(left), Some(right)) => Ok(format!("{left} {right}")),
        _ => Err(unsupported(format!("tokenizer.json merges {merge}"))),
    };
    let merges = merges.map(merge).collect::<Result<Vec<_>>>()?;

    let strings = |values: Vec<String>| Value::Array {
        elem_type: ValueType::String,
        values: values.into_iter().map(Value::String).collect(),
    };
    let kinds = Value::Array {
        elem_type: ValueType::I32,
        values: kinds.into_iter().map(Value::I32).collect(),
    };
    let id = |field| Ok::<_, ModelError>(Value::U32(count(text, field)?));
    let entries = [
        ("model", Value::String("gpt2".to_owned())),
        ("pre", Value::String(pre.to_owned())),
        ("tokens", strings(tokens)),
        ("token_type", kinds),
        ("merges", strings(merges)),
        ("bos_token_id", id("bos_token_id")?),
        ("eos_token_id", id("eos_token_id")?),
        ("padding_token_id", id("pad_token_id")?),
        ("add_bos_token", Value::Bool(true)),
        ("add_eos_token", Value::Bool(false)),
    ];
    let named = |(key, value)| (format!("tokenizer.ggml.{key}"), value);
    Ok(entries.into_iter().map(named).collect())
}

/// Refuses a file whose `key` is not what the kernels compute.
fn expect(fields: &Json, key: &str, holds: impl Fn(&Json) -> bool) -> Result<()> {
    let found = &fields[key];
    let error = || unexpected(key, "what the kernels compute", found);
    holds(found).then_some(()).ok_or_else(error)
}

fn count(fields: &Json, key: &str) -> Result<u32> {
    let number = fields[key].as_u64().and_then(|n| n.try_into().ok());
    number.ok_or_else(|| unexpected(key, "a count", &fields[key]))
}

fn real(fields: &Json, key: &str) -> Result<f64> {
    let number = fields[key].as_f64();
    number.ok_or_else(|| unexpected(key, "a number", &fields[key]))
}

fn unexpected(key: &str, expected: &str, found: &Json) -> ModelError {
    ModelError::Metadata {
        key: key.to_owned(),
        expected: expected.to_owned(),
        found: found.to_string(),
    }
}

fn unsupported(what: String) -> ModelError {
    ModelError::Unsupported(what)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn text() -> Json {
        json!({
            "model_type": "muse_glimmer_text", "hidden_activation": "silu",
            "attention_bias": false, "tie_word_embeddings": false, "post_norm_eps": 1e-8,
            "rope_parameters": {"rope_type": "default", "rope_theta": 5e5},
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [5e5, 0.0],
            "num_hidden_layers": 2, "hidden_size": 8, "intermediate_size": 16,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
            "sliding_window": 32, "rms_norm_eps": 1e-5, "output_multiplier": 0.25,
            "final_logit_softcapping": 30.0,
            "vocab_size": 4, "bos_token_id": 2, "eos_token_id": 3, "pad_token_id": 3,
        })
    }

    #[test]
    fn a_text_model_is_stated_as_in_a_gguf() {
        let metadata = Metadata::from_entries(text_entries(&text()).unwrap()).unwrap();
        let stated = |key: &str| metadata.get(&format!("{ARCHITECTURE}.{key}")).unwrap();
        assert_eq!(*stated("attention.key_length"), Value::U32(4));
        assert_eq!(*stated("logit_scale"), Value::F32(0.25));
        let slides = Value::Array {
            elem_type: ValueType::Bool,
            values: vec![Value::Bool(true), Value::Bool(false)],
        };
        assert_eq!(*stated("attention.sliding_window_pattern"), slides);
    }

    #[test]
    fn a_text_model_the_kernels_do_not_compute_is_refused() {
        for (key, value) in [
            ("hidden_activation", json!("gelu")),
            // The full layer turned too.
            ("layer_rope_theta", json!([5e5, 5e5])),
            ("num_hidden_layers", json!(null)),
        ] {
            let mut text = text();
            text[key] = value;
            assert!(text_entries(&text).is_err(), "{key}");
        }
    }

    fn tokenizer(ids: [u32; 4]) -> Json {
        let pattern = PreTokenizer::Inkling2.pattern();
        json!({
            "normalizer": null,
            "pre_tokenizer": {"pretokenizers": [{"pattern": {"Regex": pattern}}]},
            "model": {
                "type": "BPE", "vocab": {"a": ids[0], "ab": ids[1]},
                "merges": [["a", "b"], "ab a"],
            },
            "added_tokens": [
                {"id": ids[2], "content": "<begin>", "special": true},
                {"id": ids[3], "content": "<tool>", "special": false},
            ],
        })
    }

    #[test]
    fn a_tokenizer_is_stated_as_in_a_gguf() {
        let entries = tokenizer_entries(&tokenizer([1, 0, 2, 3]), &text()).unwrap();
        let metadata = Metadata::from_entries(entries).unwrap();
        let strings = |values: &[&str]| Value::Array {
            elem_type: ValueType::String,
            values: values
                .iter()
                .map(|&v| Value::String(v.to_owned()))
                .collect(),
        };
        let stated = |key: &str| metadata.get(&format!("tokenizer.ggml.{key}")).unwrap();
        assert_eq!(*stated("pre"), Value::String("inkling2".to_owned()));
        assert_eq!(
            *stated("tokens"),
            strings(&["ab", "a", "<begin>", "<tool>"])
        );
        assert_eq!(*stated("merges"), strings(&["a b", "ab a"]));
        let kinds = [
            TOKEN_TYPE_NORMAL,
            TOKEN_TYPE_NORMAL,
            TOKEN_TYPE_CONTROL,
            TOKEN_TYPE_USER_DEFINED,
        ];
        let kinds = Value::Array {
            elem_type: ValueType::I32,
            values: kinds.map(Value::I32).to_vec(),
        };
        assert_eq!(*stated("token_type"), kinds);
    }

    #[test]
    fn a_tokenizer_with_a_gap_or_a_token_outside_is_refused() {
        for ids in [[1, 0, 2, 2], [1, 0, 2, 4]] {
            assert!(
                tokenizer_entries(&tokenizer(ids), &text()).is_err(),
                "{ids:?}"
            );
        }
    }

    #[test]
    fn only_a_text_model_in_nvfp4_is_taken() {
        let config = |name: &str, algorithm: &str| {
            json!({
                "quant_method": "modelopt",
                "quantized_layers": {name: {"quant_algo": algorithm, "group_size": 16}},
            })
        };
        let layer = "model.language_model.layers.0.mlp.up_proj";
        assert!(check_quantization(&config(layer, "NVFP4")).is_ok());
        assert!(check_quantization(&config(layer, "FP8")).is_err());
        assert!(check_quantization(&config("model.vision_tower.fc", "FP8")).is_ok());
        assert!(check_quantization(&Json::Null).is_err());
    }
}
