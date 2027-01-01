//! The family's weights in GPU buffers.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/model/GgufImage.cpp and GgufPreparation.cpp (Apache-2.0; see
//! NOTICE). Changes: only the fused tensors M6 Cyber stores.

use splash_gguf::GgufFile;
use splash_metal::Device;

use super::Dimensions;
use crate::Result;
use crate::ops::StoredRows;
use crate::planes::{
    FloatAs, Floats, MlpWeights, Order, Planes, RowRange, TensorLoader, unloadable,
};
use crate::quant::QuantFormat;

/// One hyper-connection mix.
#[derive(Clone, Debug)]
pub struct HyperWeights {
    pub norm: Floats,
    pub down: Planes,
    pub up: Planes,
    /// Absent before the head, which injects nothing back.
    pub inject: Option<Floats>,
}

#[derive(Clone, Debug)]
pub struct AttentionWeights {
    /// Every head's queries, then the gate.
    pub query_gate: Planes,
    pub key: Planes,
    pub value: Planes,
    pub query_norm: Floats,
    pub key_norm: Floats,
    pub output: Planes,
    pub indexer_query: Floats,
    pub indexer_key: Floats,
    pub indexer_query_norm: Floats,
    pub indexer_key_norm: Floats,
}

#[derive(Clone, Debug)]
pub struct GdnWeights {
    pub qkv: Planes,
    pub gate: Planes,
    /// Every value head's beta, then its alpha.
    pub beta_alpha: Planes,
    pub convolution: Floats,
    pub a: Floats,
    pub dt_bias: Floats,
    pub norm: Floats,
    pub output: Planes,
}

#[derive(Clone, Debug)]
pub enum MixerWeights {
    Attention(AttentionWeights),
    Gdn(GdnWeights),
}

#[derive(Clone, Debug)]
pub struct MoeWeights {
    pub router: Floats,
    pub experts: MlpWeights,
    pub shared: MlpWeights,
    pub shared_gate: Floats,
}

/// The projections of the per-layer n-gram embedding.
#[derive(Clone, Debug)]
pub struct PleWeights {
    pub key: Planes,
    pub value: Planes,
    pub key_norm: Floats,
    pub query_norm: Floats,
    pub convolution_norm: Floats,
    pub convolution: Floats,
}

#[derive(Clone, Debug)]
pub struct LayerWeights {
    pub mixer_hyper: HyperWeights,
    pub mixer: MixerWeights,
    pub moe_hyper: HyperWeights,
    pub moe: MoeWeights,
    pub ple: Option<PleWeights>,
}

#[derive(Clone, Debug)]
pub struct HeadWeights {
    pub hyper: HyperWeights,
    pub output: Planes,
}

pub struct WeightLoader<'a> {
    tensors: TensorLoader<'a>,
    dims: &'a Dimensions,
}

impl<'a> WeightLoader<'a> {
    pub fn new(device: &'a Device, file: &'a GgufFile, dims: &'a Dimensions) -> Self {
        let tensors = TensorLoader { device, file };
        Self { tensors, dims }
    }

    /// The token embedding's rows.
    pub fn embedding(&self) -> Result<StoredRows> {
        let count = self.dims.vocabulary;
        let tensor = self
            .tensors
            .tensor("token_embd.weight", count, self.dims.hidden)?;
        Ok(StoredRows {
            format: QuantFormat::of(tensor.dtype)
                .ok_or_else(|| unloadable(&tensor, "embedding rows"))?,
            buffer: self.tensors.device.buffer_with(tensor.bytes)?,
            count,
        })
    }

    pub fn head(&self) -> Result<HeadWeights> {
        let d = self.dims;
        let stem = "output_hc";
        let down =
            self.tensors
                .planes(&whole_name(stem, "down"), d.hyper_rank, d.stream_width())?;
        Ok(HeadWeights {
            hyper: self.hyper(stem, down, None)?,
            output: self
                .tensors
                .planes("output.weight", d.vocabulary, d.hidden)?,
        })
    }

    /// The head over these `tokens` alone, in their order: whole tiles.
    pub fn head_of(&self, tokens: &[u32]) -> Result<Planes> {
        let rows = |&token| RowRange::part("output.weight", self.dims.vocabulary, token, 1);
        let rows: Vec<_> = tokens.iter().map(rows).collect();
        self.tensors.plane_parts(&rows, self.dims.hidden)
    }

    pub fn layer(&self, layer: u32) -> Result<LayerWeights> {
        let p = format!("blk.{layer}.");
        Ok(LayerWeights {
            mixer_hyper: self.injecting_hyper(&format!("{p}hc_attn"))?,
            mixer: if self.dims.is_full_attention(layer) {
                MixerWeights::Attention(self.attention(&p)?)
            } else {
                MixerWeights::Gdn(self.gdn(&p)?)
            },
            moe_hyper: self.injecting_hyper(&format!("{p}hc_ffn"))?,
            moe: self.moe(&p)?,
            ple: (layer == self.dims.ple_layer)
                .then(|| self.ple(&p))
                .transpose()?,
        })
    }

    /// A mix whose down projection and injection are one fused tensor.
    fn injecting_hyper(&self, stem: &str) -> Result<HyperWeights> {
        let (rank, streams) = (self.dims.hyper_rank, self.dims.streams);
        let width = self.dims.stream_width();
        let fused = whole_name(stem, "down_inject");
        let range = |first, rows| RowRange::part(&fused, rank + streams, first, rows);
        let down = self.tensors.plane_rows(range(0, rank), width)?;
        let inject = self
            .tensors
            .float_rows(range(rank, streams), width, FloatAs::F32)?;
        self.hyper(stem, down, Some(inject))
    }

    fn hyper(&self, stem: &str, down: Planes, inject: Option<Floats>) -> Result<HyperWeights> {
        let width = self.dims.stream_width();
        Ok(HyperWeights {
            norm: self.tensors.norm(&whole_name(stem, "norm"), width)?,
            down,
            up: self
                .tensors
                .planes(&whole_name(stem, "up"), width, self.dims.hyper_rank)?,
            inject,
        })
    }

    fn attention(&self, p: &str) -> Result<AttentionWeights> {
        let d = self.dims;
        let indexer = |name: &str, rows| {
            let tensor = format!("{p}indexer.{name}.weight");
            self.tensors
                .float_rows(RowRange::whole(&tensor, rows), d.hidden, FloatAs::Narrowest)
        };
        let norm = |name: &str, width| self.tensors.norm(&format!("{p}{name}.weight"), width);
        Ok(AttentionWeights {
            query_gate: self.tensors.planes(
                &format!("{p}attn_q.weight"),
                2 * d.attention_width(),
                d.hidden,
            )?,
            key: self
                .tensors
                .planes(&format!("{p}attn_k.weight"), d.kv_width(), d.hidden)?,
            value: self
                .tensors
                .planes(&format!("{p}attn_v.weight"), d.kv_width(), d.hidden)?,
            query_norm: norm("attn_q_norm", d.head)?,
            key_norm: norm("attn_k_norm", d.head)?,
            output: self.tensors.planes(
                &format!("{p}attn_output.weight"),
                d.hidden,
                d.attention_width(),
            )?,
            indexer_query: indexer("q_proj", d.indexer_heads * d.indexer_head)?,
            indexer_key: indexer("k_proj", d.indexer_head)?,
            indexer_query_norm: norm("indexer.q_norm", d.indexer_head)?,
            indexer_key_norm: norm("indexer.k_norm", d.indexer_head)?,
        })
    }

    fn gdn(&self, p: &str) -> Result<GdnWeights> {
        let d = self.dims;
        let (qkv, values, heads) = (d.gdn_qkv_width(), d.gdn_value_width(), d.gdn_value_heads);
        let value_heads = |from, head_rows| Order::ValueHeads {
            from,
            head_rows,
            key_heads: d.gdn_key_heads,
        };
        let value_rows = |from| value_heads(from, d.gdn_head);
        let per_head = value_heads(0, 1);

        let fused = format!("{p}attn_qkv_gate.weight");
        let fused_rows = |first, rows| RowRange::part(&fused, qkv + values, first, rows);
        let beta_alpha = format!("{p}ssm_beta_alpha.weight");
        let head_rows =
            |first| RowRange::part(&beta_alpha, 2 * heads, first, heads).ordered(per_head);
        let keys = 2 * d.gdn_key_width();
        Ok(GdnWeights {
            qkv: self
                .tensors
                .plane_rows(fused_rows(0, qkv).ordered(value_rows(keys)), d.hidden)?,
            gate: self
                .tensors
                .plane_rows(fused_rows(qkv, values).ordered(value_rows(0)), d.hidden)?,
            beta_alpha: self
                .tensors
                .plane_parts(&[head_rows(0), head_rows(heads)], d.hidden)?,
            convolution: self.tensors.float_rows(
                RowRange::whole(&format!("{p}ssm_conv1d.weight"), qkv).ordered(value_rows(keys)),
                d.conv_taps,
                FloatAs::Bf16,
            )?,
            a: self.tensors.float_rows(
                RowRange::whole(&format!("{p}ssm_a"), heads).ordered(per_head),
                1,
                FloatAs::F32,
            )?,
            dt_bias: self.tensors.float_rows(
                RowRange::whole(&format!("{p}ssm_dt.bias"), heads).ordered(per_head),
                1,
                FloatAs::Bf16,
            )?,
            norm: self
                .tensors
                .norm(&format!("{p}ssm_norm.weight"), d.gdn_head)?,
            output: self
                .tensors
                .planes(&format!("{p}ssm_out.weight"), d.hidden, values)?,
        })
    }

    fn moe(&self, p: &str) -> Result<MoeWeights> {
        let d = self.dims;
        let mlp = |suffix: &str, count: u32| -> Result<MlpWeights> {
            let name = |part: &str| format!("{p}ffn_{part}_{suffix}.weight");
            Ok(MlpWeights {
                gate: self
                    .tensors
                    .planes(&name("gate"), count * d.expert_width, d.hidden)?,
                up: self
                    .tensors
                    .planes(&name("up"), count * d.expert_width, d.hidden)?,
                down: self
                    .tensors
                    .planes(&name("down"), count * d.hidden, d.expert_width)?,
            })
        };
        let gate = |name: &str, rows, load| {
            let tensor = format!("{p}{name}.weight");
            self.tensors
                .float_rows(RowRange::whole(&tensor, rows), d.hidden, load)
        };
        Ok(MoeWeights {
            router: gate("ffn_gate_inp", d.experts, FloatAs::Narrowest)?,
            experts: mlp("exps", d.experts)?,
            shared: mlp("shexp", 1)?,
            shared_gate: gate("ffn_gate_inp_shexp", 1, FloatAs::F32)?,
        })
    }

    fn ple(&self, p: &str) -> Result<PleWeights> {
        let d = self.dims;
        let streams = d.stream_width();
        Ok(PleWeights {
            key: self
                .tensors
                .planes(&format!("{p}ple_key.weight"), streams, d.ple_width())?,
            value: self
                .tensors
                .planes(&format!("{p}ple_value.weight"), d.hidden, d.ple_width())?,
            key_norm: self
                .tensors
                .norm(&format!("{p}ple_norm_key.weight"), streams)?,
            query_norm: self
                .tensors
                .norm(&format!("{p}ple_norm_query.weight"), streams)?,
            convolution_norm: self
                .tensors
                .norm(&format!("{p}ple_norm_conv.weight"), streams)?,
            convolution: self.tensors.float_rows(
                RowRange::whole(&format!("{p}ple_conv1d.weight"), streams),
                d.conv_taps,
                FloatAs::F32,
            )?,
        })
    }
}

fn whole_name(stem: &str, part: &str) -> String {
    format!("{stem}_{part}.weight")
}
