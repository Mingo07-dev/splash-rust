//! The family's weights in GPU buffers.
//!
//! Translated in part from iansltx/splash (bb82b06f),
//! runtime/model/NemoWeights.cpp (Apache-2.0; see NOTICE). Changes: only the
//! file that names the family `nemochonk`, whose residual weights are stored
//! as they are used; every expert stays in memory; embedding rows are widened
//! on the CPU from the mapped file, never the table.

use splash_gguf::{GgufFile, TensorType, TensorView, dequantize_to_vec, prefetch};
use splash_metal::{Buffer, Device};

use super::Dimensions;
use super::dimensions::{FeedForward, LayerKind, Mixer};
use crate::Result;
use crate::float::bf16_bits;
use crate::planes::{FloatAs, Floats, Planes, RowRange, TensorLoader, tensor_of};

/// Outputs a float projection computes at a time.
const FLOAT_OUTPUTS: usize = 8;

/// How a block takes its input from the residual streams.
#[derive(Clone, Debug)]
pub struct ReadWeights {
    /// One for each stream.
    pub streams: Floats,
    pub norm: Floats,
}

/// How a block's output goes into the residual streams.
#[derive(Clone, Debug)]
pub struct WriteWeights {
    /// What each stream takes of each: a row a stream.
    pub mix: Floats,
    /// What each stream takes of the output.
    pub streams: Floats,
}

#[derive(Clone, Debug)]
pub struct GdpWeights {
    /// The queries, the keys and the values of each write, then the gate, in
    /// segments of one type each.
    pub qkvg: Vec<Planes>,
    /// The beta of each write, then the alpha; then outputs that are zero.
    pub beta_alpha: Planes,
    /// Each channel's taps, the oldest row's first.
    pub convolution: Floats,
    pub a: Floats,
    pub dt_bias: Floats,
    pub norm: Floats,
    pub output: Planes,
}

impl GdpWeights {
    /// What the recurrence reads besides its rows: the taps, `a`, the bias of
    /// the time step and the norm.
    pub(crate) fn floats(&self) -> [&Buffer; 4] {
        [&self.convolution, &self.a, &self.dt_bias, &self.norm].map(|floats| &floats.buffer)
    }
}

#[derive(Clone, Debug)]
pub struct LayerNorm {
    pub weight: Floats,
    pub bias: Floats,
}

#[derive(Clone, Debug)]
pub struct SparseAttentionWeights {
    /// The queries of all heads, then their one key, then their one value, in
    /// segments of one type each.
    pub qkv: Vec<Planes>,
    pub output: Planes,
    pub indexer_query_norm: LayerNorm,
    pub indexer_query: Planes,
    pub indexer_key: Planes,
    pub indexer_key_norm: LayerNorm,
    /// What each of the indexer's heads weighs; then outputs that are zero.
    pub indexer_weights: Floats,
}

#[derive(Clone, Debug)]
pub enum MixerWeights {
    Gdp(GdpWeights),
    SparseAttention(SparseAttentionWeights),
}

/// Outputs of a projection's `segments`.
pub(crate) fn outputs(segments: &[Planes]) -> u32 {
    segments.iter().map(|segment| segment.rows).sum()
}

/// Two projections with an activation between them.
#[derive(Clone, Debug)]
pub struct DenseWeights {
    pub up: Planes,
    pub down: Planes,
}

#[derive(Clone, Debug)]
pub struct MoeWeights {
    /// What the router and the experts read: the streams before the mixer.
    pub read: ReadWeights,
    pub router: Floats,
    /// What an expert's score takes before the experts are ranked by it.
    pub bias: Floats,
    pub latent_down: Planes,
    pub latent_up: Planes,
    /// Of the experts' weighed sum.
    pub routed_norm: Floats,
    /// The rows of every expert, one expert after another.
    pub experts: DenseWeights,
    pub shared: DenseWeights,
}

#[derive(Clone, Debug)]
pub enum FeedForwardWeights {
    Dense(DenseWeights),
    Experts(Box<MoeWeights>),
}

/// What follows a mixer in its layer.
#[derive(Clone, Debug)]
pub struct FeedForwardBlock {
    pub read: ReadWeights,
    pub weights: FeedForwardWeights,
    pub write: WriteWeights,
}

#[derive(Clone, Debug)]
pub struct LayerWeights {
    pub read: ReadWeights,
    pub mixer: MixerWeights,
    pub write: WriteWeights,
    pub feed_forward: Option<FeedForwardBlock>,
}

#[derive(Clone, Debug)]
pub struct HeadWeights {
    pub read: ReadWeights,
    pub output: Planes,
}

/// The embedding table, left in the mapped file.
#[derive(Clone, Debug)]
pub struct EmbeddingWeights<'a> {
    dtype: TensorType,
    table: &'a [u8],
    row_bytes: usize,
}

impl<'a> EmbeddingWeights<'a> {
    pub fn open(file: &'a GgufFile, dims: &Dimensions) -> Result<Self> {
        let TensorView { dtype, bytes, .. } =
            tensor_of(file, "token_embd.weight", dims.vocabulary, dims.hidden)?;
        Ok(Self {
            dtype,
            table: bytes,
            row_bytes: bytes.len() / dims.vocabulary as usize,
        })
    }

    /// Writes the rows of `tokens`, all of the vocabulary, to `output` in
    /// bf16. Some may still be on the disk, so all are asked for before the
    /// first is read.
    pub fn write_rows(&self, tokens: &[u32], output: &Buffer) -> Result<()> {
        let row = |&token: &u32| &self.table[token as usize * self.row_bytes..][..self.row_bytes];
        tokens.iter().map(row).for_each(prefetch);
        let mut at = 0;
        for row in tokens.iter().map(row) {
            let values = dequantize_to_vec(self.dtype, row)?;
            let bits: Vec<u16> = values.into_iter().map(bf16_bits).collect();
            let bytes = size_of_val(&bits[..]);
            output.view(at, bytes)?.write(&bits)?;
            at += bytes;
        }
        Ok(())
    }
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

    pub fn head(&self) -> Result<HeadWeights> {
        let d = self.dims;
        Ok(HeadWeights {
            read: self.read("hc_head_read.weight", "output_norm.weight")?,
            output: self
                .tensors
                .planes("output.weight", d.vocabulary, d.hidden)?,
        })
    }

    /// Layer `layer`, of `kind`.
    pub fn layer(&self, layer: u32, kind: LayerKind) -> Result<LayerWeights> {
        let of_layer = LayerLoader {
            loader: self,
            layer,
        };
        Ok(LayerWeights {
            read: of_layer.read("hc_attn_read", "attn_norm")?,
            mixer: match kind.mixer {
                Mixer::Gdp => MixerWeights::Gdp(of_layer.gdp()?),
                Mixer::SparseAttention => {
                    MixerWeights::SparseAttention(of_layer.sparse_attention()?)
                }
            },
            write: of_layer.write("hc_attn")?,
            feed_forward: kind
                .feed_forward
                .map(|kind| of_layer.feed_forward(kind))
                .transpose()?,
        })
    }

    fn read(&self, streams: &str, norm: &str) -> Result<ReadWeights> {
        Ok(ReadWeights {
            streams: self.tensors.norm(streams, self.dims.streams)?,
            norm: self.tensors.norm(norm, self.dims.hidden)?,
        })
    }
}

/// Loads the tensors of one layer, by their names in it.
struct LayerLoader<'l, 'a> {
    loader: &'l WeightLoader<'a>,
    layer: u32,
}

impl LayerLoader<'_, '_> {
    fn dims(&self) -> &Dimensions {
        self.loader.dims
    }

    fn name(&self, tensor: &str) -> String {
        format!("blk.{}.{tensor}", self.layer)
    }

    fn weight(&self, tensor: &str) -> String {
        self.name(&format!("{tensor}.weight"))
    }

    fn row(&self, tensor: &str, width: u32) -> Result<Floats> {
        self.loader.tensors.norm(&self.name(tensor), width)
    }

    fn planes(&self, tensor: &str, rows: u32, columns: u32) -> Result<Planes> {
        let name = self.weight(tensor);
        self.loader.tensors.planes(&name, rows, columns)
    }

    /// Projections of a hidden row, each of some outputs, one after another.
    fn fused(&self, parts: &[(&str, u32)]) -> Result<Vec<Planes>> {
        let names: Vec<_> = parts.iter().map(|(name, _)| self.weight(name)).collect();
        let parts = names.iter().zip(parts);
        let ranges: Vec<_> = parts
            .map(|(name, &(_, rows))| RowRange::whole(name, rows))
            .collect();
        self.loader.tensors.plane_runs(&ranges, self.dims().hidden)
    }

    /// The betas of each write and the alphas, padded to whole tiles.
    fn beta_alpha(&self) -> Result<Planes> {
        let d = self.dims();
        let [beta, alpha] = ["ssm_beta", "ssm_alpha"].map(|name| self.weight(name));
        let ranges = [
            RowRange::whole(&beta, d.gdp_writes * d.gdp_heads),
            RowRange::whole(&alpha, d.gdp_heads),
        ];
        self.loader.tensors.padded_plane_parts(&ranges, d.hidden)
    }

    fn read(&self, streams: &str, norm: &str) -> Result<ReadWeights> {
        self.loader.read(&self.weight(streams), &self.weight(norm))
    }

    fn write(&self, block: &str) -> Result<WriteWeights> {
        let streams = self.dims().streams;
        Ok(WriteWeights {
            mix: self.row(&format!("{block}_mix.weight"), streams * streams)?,
            streams: self.row(&format!("{block}_write.weight"), streams)?,
        })
    }

    fn gdp(&self) -> Result<GdpWeights> {
        let d = self.dims();
        let (keys, values, writes) = (d.gdp_key_width(), d.gdp_width(), d.gdp_writes);
        Ok(GdpWeights {
            qkvg: self.fused(&[
                ("attn_q", keys),
                ("attn_k", writes * keys),
                ("attn_v", writes * values),
                ("attn_gate", values),
            ])?,
            beta_alpha: self.beta_alpha()?,
            convolution: self.row("ssm_conv1d.weight", d.conv_taps * d.gdp_mixed())?,
            a: self.row("ssm_a.weight", d.gdp_heads)?,
            dt_bias: self.row("ssm_dt.bias", d.gdp_heads)?,
            norm: self.row("ssm_norm.weight", values)?,
            output: self.planes("attn_output", d.hidden, values)?,
        })
    }

    fn layer_norm(&self, tensor: &str, width: u32) -> Result<LayerNorm> {
        Ok(LayerNorm {
            weight: self.row(&format!("{tensor}.weight"), width)?,
            bias: self.row(&format!("{tensor}.bias"), width)?,
        })
    }

    fn sparse_attention(&self) -> Result<SparseAttentionWeights> {
        let d = self.dims();
        Ok(SparseAttentionWeights {
            qkv: self.fused(&[
                ("attn_q", d.attention_width()),
                ("attn_k", d.head),
                ("attn_v", d.head),
            ])?,
            output: self.planes("attn_output", d.hidden, d.attention_width())?,
            indexer_query_norm: self.layer_norm("indexer.q_norm", d.hidden)?,
            indexer_query: self.planes("indexer.attn_q_b", d.indexer_width(), d.hidden)?,
            indexer_key: self.planes("indexer.attn_k", d.indexer_head, d.hidden)?,
            indexer_key_norm: self.layer_norm("indexer.k_norm", d.indexer_head)?,
            indexer_weights: self.indexer_weights()?,
        })
    }

    fn indexer_weights(&self) -> Result<Floats> {
        let d = self.dims();
        let name = self.weight("indexer.proj");
        let tensors = self.loader.tensors;
        let mut values = tensors.values(&RowRange::whole(&name, d.indexer_heads), d.hidden)?;
        let rows = (d.indexer_heads as usize).next_multiple_of(FLOAT_OUTPUTS);
        values.resize(rows * d.hidden as usize, 0.0);
        Ok(Floats {
            dtype: TensorType::F32,
            rows: rows as u32,
            columns: d.hidden,
            buffer: tensors.device.buffer_with(&values)?,
        })
    }

    fn feed_forward(&self, kind: FeedForward) -> Result<FeedForwardBlock> {
        Ok(FeedForwardBlock {
            read: self.read("hc_ffn_read", "ffn_norm")?,
            weights: match kind {
                FeedForward::Dense => {
                    let (hidden, width) = (self.dims().hidden, self.dims().mlp);
                    FeedForwardWeights::Dense(DenseWeights {
                        up: self.planes("ffn_up", width, hidden)?,
                        down: self.planes("ffn_down", hidden, width)?,
                    })
                }
                FeedForward::Experts => FeedForwardWeights::Experts(Box::new(self.moe()?)),
            },
            write: self.write("hc_ffn")?,
        })
    }

    fn moe(&self) -> Result<MoeWeights> {
        let d = self.dims();
        let name = self.weight("ffn_gate_inp");
        let router = RowRange::whole(&name, d.experts);
        Ok(MoeWeights {
            read: self.read("hc_moe_read", "ffn_pre_exp_norm")?,
            router: self
                .loader
                .tensors
                .float_rows(router, d.hidden, FloatAs::F32)?,
            bias: self.row("exp_probs_b.bias", d.experts)?,
            latent_down: self.planes("ffn_latent_down", d.latent, d.hidden)?,
            latent_up: self.planes("ffn_latent_up", d.hidden, d.latent)?,
            routed_norm: self.row("ffn_routed_norm.weight", d.latent)?,
            experts: DenseWeights {
                up: self.planes("ffn_up_exps", d.experts * d.expert_width, d.latent)?,
                down: self.planes("ffn_down_exps", d.experts * d.latent, d.expert_width)?,
            },
            shared: DenseWeights {
                up: self.planes("ffn_up_shexp", d.expert_width, d.hidden)?,
                down: self.planes("ffn_down_shexp", d.hidden, d.expert_width)?,
            },
        })
    }
}
