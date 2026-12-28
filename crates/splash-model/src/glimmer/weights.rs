//! The family's weights in GPU buffers.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/model/MuseGlimmerGguf.cpp and GgufPreparation.cpp (Apache-2.0; see
//! NOTICE). Changes: the gate rows of each query head follow its query rows,
//! as the attention kernels here read them, not those of every head; the
//! embedding's rows are copied from the mapped file as steps need them, never
//! the table.

use splash_gguf::{GgufFile, TensorType, prefetch};
use splash_metal::{Buffer, Device, Storage};

use super::Dimensions;
use crate::Result;
use crate::planes::{
    Floats, MlpWeights, Order, Planes, RowRange, TensorLoader, tensor_of, unloadable,
};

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

#[derive(Clone, Debug)]
pub struct EmbeddingWeights<'a> {
    /// The table, 756 MB, left in the mapped file.
    table: &'a [u8],
    row_bytes: usize,
    /// The norm its rows pass before the first layer: ones, as it has no
    /// weights.
    pub norm: Floats,
}

/// The embedding table's rows of some tokens.
#[derive(Clone, Debug)]
pub struct TokenRows {
    /// Q4_K rows as stored, one a token.
    pub table: Buffer,
    /// Which of them is each token's: u32.
    pub places: Buffer,
    pub count: u32,
}

impl<'a> EmbeddingWeights<'a> {
    pub fn open(device: &Device, file: &'a GgufFile, dims: &Dimensions) -> Result<Self> {
        let tensor = tensor_of(file, "token_embd.weight", dims.vocabulary, dims.hidden)?;
        if tensor.dtype != TensorType::Q4_K {
            return Err(unloadable(&tensor, "embedding rows"));
        }
        Ok(Self {
            table: tensor.bytes,
            row_bytes: tensor.bytes.len() / dims.vocabulary as usize,
            norm: Floats::row(device, &vec![1.0; dims.hidden as usize])?,
        })
    }

    /// The rows of `tokens`, all of the vocabulary. Some may still be on the
    /// disk, so all are asked for before the first is read.
    pub fn rows(&self, device: &Device, tokens: &[u32]) -> Result<TokenRows> {
        let row_bytes = self.row_bytes;
        let row = |&token: &u32| &self.table[token as usize * row_bytes..][..row_bytes];
        tokens.iter().map(row).for_each(prefetch);
        let table = device.buffer(tokens.len() * row_bytes, Storage::Shared)?;
        for (place, row) in tokens.iter().map(row).enumerate() {
            table.view(place * row_bytes, row_bytes)?.write(row)?;
        }
        let count = tokens.len() as u32;
        Ok(TokenRows {
            table,
            places: device.buffer_with(&(0..count).collect::<Vec<_>>())?,
            count,
        })
    }
}

#[derive(Clone, Debug)]
pub struct HeadWeights {
    /// The final norm, times the logits' multiplier.
    pub norm: Floats,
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

    pub fn head(&self) -> Result<HeadWeights> {
        let d = self.dims;
        let norm = RowRange::whole("output_norm.weight", 1);
        let scaled = |weight: f32| (f64::from(weight) * d.logit_multiplier) as f32;
        let norm = self.tensors.values(&norm, d.hidden)?;
        let norm: Vec<f32> = norm.into_iter().map(scaled).collect();
        Ok(HeadWeights {
            norm: Floats::row(self.tensors.device, &norm)?,
            output: self
                .tensors
                .planes("output.weight", d.vocabulary, d.hidden)?,
        })
    }

    pub fn layer(&self, layer: u32) -> Result<LayerWeights> {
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
