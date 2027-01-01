//! The family's weights in GPU buffers.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/model/MuseGlimmerGguf.cpp and GgufPreparation.cpp (Apache-2.0; see
//! NOTICE). Changes: the gate rows of each query head follow its query rows,
//! as the attention kernels here read them, not those of every head; the
//! embedding's rows are copied from the mapped file as steps need them, never
//! the table.

use splash_gguf::{GgufFile, Metadata, prefetch};
use splash_metal::{Buffer, Device};

use super::Dimensions;
use super::checkpoint::Checkpoint;
use crate::Result;
use crate::model_file::ModelFile;
use crate::nvfp4::{Nvfp4Weights, nvfp4_blocks};
use crate::ops::StoredRows;
use crate::planes::{
    Floats, MlpWeights, Order, Planes, RowRange, TensorLoader, tensor_of, unloadable,
};
use crate::quant::{NVFP4, QuantFormat};

#[derive(Clone, Debug)]
pub struct AttentionWeights {
    /// The queries of each head, then its gate, a head after another.
    pub query_gate: Planes,
    pub key: Planes,
    pub value: Planes,
    /// Of one head's queries, their scale included.
    pub query_norm: Floats,
    pub key_norm: Floats,
    pub output: Planes,
}

#[derive(Clone, Debug)]
pub struct LayerWeights {
    pub attention_norm: Floats,
    pub attention: AttentionWeights,
    pub attention_post_norm: Floats,
    pub mlp_norm: Floats,
    pub mlp: MlpWeights,
    pub mlp_post_norm: Floats,
}

/// The final norm's `weights`, times the logits' multiplier.
pub(super) fn scaled_norm(device: &Device, dims: &Dimensions, weights: Vec<f32>) -> Result<Floats> {
    let scaled = |weight: f32| (f64::from(weight) * dims.logit_multiplier) as f32;
    let weights: Vec<f32> = weights.into_iter().map(scaled).collect();
    Floats::row(device, &weights)
}

/// Where a model's weights are.
#[derive(Clone, Copy)]
pub enum Source<'a> {
    Gguf(&'a GgufFile),
    Checkpoint(&'a Checkpoint),
}

impl<'a> From<&'a GgufFile> for Source<'a> {
    fn from(file: &'a GgufFile) -> Self {
        Self::Gguf(file)
    }
}

impl<'a> From<&'a Checkpoint> for Source<'a> {
    fn from(checkpoint: &'a Checkpoint) -> Self {
        Self::Checkpoint(checkpoint)
    }
}

impl<'a> From<&'a ModelFile> for Source<'a> {
    fn from(file: &'a ModelFile) -> Self {
        match file {
            ModelFile::Gguf(file) => Self::Gguf(file),
            ModelFile::Checkpoint(checkpoint) => Self::Checkpoint(checkpoint),
        }
    }
}

impl<'a> Source<'a> {
    pub(super) fn metadata(self) -> &'a Metadata {
        match self {
            Self::Gguf(file) => &file.header().metadata,
            Self::Checkpoint(checkpoint) => &checkpoint.metadata,
        }
    }
}

/// The embedding table, about 750 MB, left in the mapped file.
#[derive(Clone, Debug)]
enum Table<'a> {
    Blocks {
        format: &'static QuantFormat,
        rows: &'a [u8],
    },
    Nvfp4(Nvfp4Weights<'a>),
}

#[derive(Clone, Debug)]
pub struct EmbeddingWeights<'a> {
    table: Table<'a>,
    vocabulary: usize,
    /// The norm its rows pass before the first layer: ones, as it has no
    /// weights.
    pub norm: Floats,
}

/// The embedding table's rows of some tokens.
#[derive(Clone, Debug)]
pub struct TokenRows {
    /// One a token.
    pub table: StoredRows,
    /// Which of them is each token's: u32.
    pub places: Buffer,
}

impl<'a> EmbeddingWeights<'a> {
    pub fn open(device: &Device, source: impl Into<Source<'a>>, dims: &Dimensions) -> Result<Self> {
        let table = match source.into() {
            Source::Gguf(file) => {
                let tensor = tensor_of(file, "token_embd.weight", dims.vocabulary, dims.hidden)?;
                Table::Blocks {
                    format: QuantFormat::of(tensor.dtype)
                        .ok_or_else(|| unloadable(&tensor, "embedding rows"))?,
                    rows: tensor.bytes,
                }
            }
            Source::Checkpoint(checkpoint) => Table::Nvfp4(checkpoint.embedding(dims)?),
        };
        Ok(Self {
            table,
            vocabulary: dims.vocabulary as usize,
            norm: Floats::row(device, &vec![1.0; dims.hidden as usize])?,
        })
    }

    /// The rows of `tokens`, all of the vocabulary.
    pub fn rows(&self, device: &Device, tokens: &[u32]) -> Result<TokenRows> {
        let count = tokens.len() as u32;
        let (format, buffer) = match &self.table {
            Table::Blocks { format, rows } => {
                (*format, device.buffer_with(&self.gather(rows, tokens))?)
            }
            Table::Nvfp4(weights) => {
                let blocks = nvfp4_blocks(Nvfp4Weights {
                    codes: &self.gather(weights.codes, tokens),
                    scales: &self.gather(weights.scales, tokens),
                    tensor_scale: weights.tensor_scale,
                })?;
                (&NVFP4, device.buffer_with(&blocks)?)
            }
        };
        Ok(TokenRows {
            table: StoredRows {
                format,
                buffer,
                count,
            },
            places: device.buffer_with(&(0..count).collect::<Vec<_>>())?,
        })
    }

    /// The rows of `tokens` in a `table` of the vocabulary's. Some may still be
    /// on the disk, so all are asked for before the first is read.
    fn gather(&self, table: &[u8], tokens: &[u32]) -> Vec<u8> {
        let row_bytes = table.len() / self.vocabulary;
        let row = |&token: &u32| &table[token as usize * row_bytes..][..row_bytes];
        tokens.iter().map(row).for_each(prefetch);
        tokens.iter().flat_map(row).copied().collect()
    }
}

#[derive(Clone, Debug)]
pub struct HeadWeights {
    /// The final norm, times the logits' multiplier.
    pub norm: Floats,
    pub output: Planes,
}

pub struct WeightLoader<'a> {
    device: &'a Device,
    source: Source<'a>,
    dims: &'a Dimensions,
}

impl<'a> WeightLoader<'a> {
    pub fn new(device: &'a Device, source: impl Into<Source<'a>>, dims: &'a Dimensions) -> Self {
        let source = source.into();
        Self {
            device,
            source,
            dims,
        }
    }

    pub fn head(&self) -> Result<HeadWeights> {
        let (device, dims) = (self.device, self.dims);
        match self.source {
            Source::Gguf(file) => GgufLoader::new(device, file, dims).head(),
            Source::Checkpoint(checkpoint) => checkpoint.head(device, dims),
        }
    }

    pub fn layer(&self, layer: u32) -> Result<LayerWeights> {
        let (device, dims) = (self.device, self.dims);
        match self.source {
            Source::Gguf(file) => GgufLoader::new(device, file, dims).layer(layer),
            Source::Checkpoint(checkpoint) => checkpoint.layer(device, dims, layer),
        }
    }
}

struct GgufLoader<'a> {
    tensors: TensorLoader<'a>,
    dims: &'a Dimensions,
}

impl<'a> GgufLoader<'a> {
    fn new(device: &'a Device, file: &'a GgufFile, dims: &'a Dimensions) -> Self {
        let tensors = TensorLoader { device, file };
        Self { tensors, dims }
    }

    fn head(&self) -> Result<HeadWeights> {
        let d = self.dims;
        let norm = RowRange::whole("output_norm.weight", 1);
        let norm = self.tensors.values(&norm, d.hidden)?;
        Ok(HeadWeights {
            norm: scaled_norm(self.tensors.device, d, norm)?,
            output: self
                .tensors
                .planes("output.weight", d.vocabulary, d.hidden)?,
        })
    }

    fn layer(&self, layer: u32) -> Result<LayerWeights> {
        let d = self.dims;
        let name = |tensor: &str| format!("blk.{layer}.{tensor}.weight");
        let norm = |tensor: &str| self.tensors.norm(&name(tensor), d.hidden);
        let planes =
            |tensor: &str, rows, columns| self.tensors.planes(&name(tensor), rows, columns);
        Ok(LayerWeights {
            attention_norm: norm("attn_norm")?,
            attention: self.attention(&name)?,
            attention_post_norm: norm("post_attention_norm")?,
            mlp_norm: norm("ffn_norm")?,
            mlp: MlpWeights {
                gate: planes("ffn_gate", d.mlp, d.hidden)?,
                up: planes("ffn_up", d.mlp, d.hidden)?,
                down: planes("ffn_down", d.hidden, d.mlp)?,
            },
            mlp_post_norm: norm("post_ffw_norm")?,
        })
    }

    /// The file stores the two rows of each rotated pair of a head's queries
    /// and keys side by side; the kernels read the first of every pair, then
    /// the seconds.
    fn attention(&self, name: &dyn Fn(&str) -> String) -> Result<AttentionWeights> {
        let d = self.dims;
        let paired = Order::PairedHeads { head_rows: d.head };
        let (query, gate) = (name("attn_q"), name("attn_gate"));
        let of_head = |tensor, head| RowRange::part(tensor, d.attention_width(), head, d.head);
        let heads = (0..d.attention_width()).step_by(d.head as usize);
        let query_gate: Vec<_> = heads
            .flat_map(|head| [of_head(&query, head).ordered(paired), of_head(&gate, head)])
            .collect();
        let key = name("attn_k");
        // A norm's weights go with the rows they scale.
        let norm = |tensor: &str| {
            let name = name(tensor);
            let values = RowRange::whole(&name, d.head).ordered(paired);
            Floats::row(self.tensors.device, &self.tensors.values(&values, 1)?)
        };
        Ok(AttentionWeights {
            query_gate: self.tensors.plane_parts(&query_gate, d.hidden)?,
            key: self.tensors.plane_rows(
                RowRange::whole(&key, d.kv_width()).ordered(paired),
                d.hidden,
            )?,
            value: self
                .tensors
                .planes(&name("attn_v"), d.kv_width(), d.hidden)?,
            query_norm: norm("attn_q_norm")?,
            key_norm: norm("attn_k_norm")?,
            output: self
                .tensors
                .planes(&name("attn_output"), d.hidden, d.attention_width())?,
        })
    }
}
