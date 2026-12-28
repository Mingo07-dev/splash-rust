//! Loads a draft's safetensors into GPU buffers: projections in 4 bits, rounded
//! to affine groups or as they were packed, everything else in bf16 as stored.

use std::ops::Range;
use std::path::Path;

use splash_gguf::TensorType;
use splash_metal::Device;

use super::DraftDimensions;
use super::dimensions::StoredProjections;
use crate::affine::quantize_affine4;
use crate::fractional::{FRACTIONAL_GROUP, FractionalWeights, q4_k_blocks};
use crate::ops::CONV_STAGES;
use crate::planes::{Floats, MlpWeights, Planes};
use crate::quant::{AFFINE4, QuantFormat, TILE_ROWS};
use crate::safetensors::{Dtype, SafetensorsFile};
use crate::{ModelError, Result};

/// Rows of a projection made at a time: the system's allocator keeps the memory
/// of a whole one for the process after it is freed.
const RUN: u32 = 8 * TILE_ROWS;

pub struct DraftWeights {
    /// Projects a row's captured target layers to one hidden row.
    pub context: Planes,
    pub context_norm: Floats,
    pub layers: Vec<DraftLayerWeights>,
    pub norm: Floats,
    pub selector: SelectorWeights,
}

pub struct DraftLayerWeights {
    pub attention_norm: Floats,
    pub attention_conv: ConvWeights,
    /// Query, key and value rows, in this order.
    pub qkv: Planes,
    pub query_norm: Floats,
    pub key_norm: Floats,
    pub output: Planes,
    pub mlp_norm: Floats,
    pub mlp_conv: ConvWeights,
    pub mlp: MlpWeights,
}

/// The two convolutions around a sublayer.
pub struct ConvWeights {
    /// A row for each tap of each stage.
    pub base: Floats,
    /// Projects a row to what its channel groups add to `base`.
    pub kernel: Planes,
}

/// What scores pairs of tokens that follow each other.
pub struct SelectorWeights {
    pub hidden: Planes,
    /// Rows by token.
    pub predecessor: Floats,
    pub successor: Floats,
}

impl DraftWeights {
    /// The weights of `model.safetensors` in `folder`.
    pub fn load(device: &Device, folder: &Path, dims: &DraftDimensions) -> Result<Self> {
        let file = SafetensorsFile::open(folder.join("model.safetensors"))?;
        let loader = Loader {
            device,
            file: &file,
            dims,
        };
        loader.weights()
    }
}

struct Loader<'a> {
    device: &'a Device,
    file: &'a SafetensorsFile,
    dims: &'a DraftDimensions,
}

impl Loader<'_> {
    fn weights(&self) -> Result<DraftWeights> {
        let d = self.dims;
        let captured = d.captured_layers.len() as u32 * d.hidden;
        let codebook = |name: &str| {
            let name = format!("candidate_selector.{name}_codebook");
            self.floats(&name, &[d.vocabulary, d.selector_rank])
        };
        Ok(DraftWeights {
            context: self.projection(&[("fc", d.hidden)], captured)?,
            context_norm: self.floats("hidden_norm.weight", &[d.hidden])?,
            layers: (0..d.layers)
                .map(|layer| self.layer(layer))
                .collect::<Result<_>>()?,
            norm: self.floats("norm.weight", &[d.hidden])?,
            selector: SelectorWeights {
                hidden: self.rounded(
                    &[("candidate_selector.hidden_projection", d.selector_rank)],
                    d.hidden,
                )?,
                predecessor: codebook("predecessor")?,
                successor: codebook("successor")?,
            },
        })
    }

    fn layer(&self, layer: u32) -> Result<DraftLayerWeights> {
        let d = self.dims;
        let name = |part: &str| format!("layers.{layer}.{part}");
        let norm = |part: &str, width| self.floats(&name(&format!("{part}.weight")), &[width]);
        let projection =
            |part: &str, rows, columns| self.projection(&[(&name(part), rows)], columns);
        let (queries, values) = (d.heads * d.head, d.kv_heads * d.head);
        let [query, key, value] = ["q", "k", "v"].map(|p| name(&format!("self_attn.{p}_proj")));
        Ok(DraftLayerWeights {
            attention_norm: norm("input_layernorm", d.hidden)?,
            attention_conv: self.conv(&name("attention_conv"))?,
            qkv: self.projection(
                &[(&query, queries), (&key, values), (&value, values)],
                d.hidden,
            )?,
            query_norm: norm("self_attn.q_norm", d.head)?,
            key_norm: norm("self_attn.k_norm", d.head)?,
            output: projection("self_attn.o_proj", d.hidden, queries)?,
            mlp_norm: norm("post_attention_layernorm", d.hidden)?,
            mlp_conv: self.conv(&name("mlp_conv"))?,
            mlp: MlpWeights {
                gate: projection("mlp.gate_proj", d.mlp_width, d.hidden)?,
                up: projection("mlp.up_proj", d.mlp_width, d.hidden)?,
                down: projection("mlp.down_proj", d.hidden, d.mlp_width)?,
            },
        })
    }

    fn conv(&self, stem: &str) -> Result<ConvWeights> {
        let d = self.dims;
        let added = CONV_STAGES * d.conv_taps * (d.hidden / d.conv_group);
        Ok(ConvWeights {
            base: self.floats(
                &format!("{stem}.base_kernel"),
                &[CONV_STAGES, d.conv_taps, d.hidden],
            )?,
            kernel: self.rounded(&[(&format!("{stem}.kernel_projection"), added)], d.hidden)?,
        })
    }

    /// The projections `parts`, named with their rows, one after the other, as
    /// the config says that they are stored.
    fn projection(&self, parts: &[(&str, u32)], columns: u32) -> Result<Planes> {
        match self.dims.projections {
            StoredProjections::Bf16 => self.rounded(parts, columns),
            StoredProjections::FractionalQ4 => self.packed(parts, columns),
        }
    }

    /// Projections stored in bf16.
    fn rounded(&self, parts: &[(&str, u32)], columns: u32) -> Result<Planes> {
        self.planes(&AFFINE4, parts, columns, |stem, rows, run| {
            let weights = self.bf16(&format!("{stem}.weight"), &[rows, columns])?;
            quantize_affine4(rows_of(weights, rows, run))
        })
    }

    /// Projections stored in fractional_q4.
    fn packed(&self, parts: &[(&str, u32)], columns: u32) -> Result<Planes> {
        let format = QuantFormat::of(TensorType::Q4_K).expect("the kernels take Q4_K");
        let groups = columns / FRACTIONAL_GROUP as u32;
        self.planes(format, parts, columns, |stem, rows, run| {
            let part = |name: &str, columns, dtype| {
                let stored = self.bytes(&format!("{stem}.weight_{name}"), &[rows, columns], dtype);
                stored.map(|bytes| rows_of(bytes, rows, run.clone()))
            };
            q4_k_blocks(FractionalWeights {
                codes: part("packed", columns / 2, Dtype::U8)?,
                scales: part("scale", groups, Dtype::F16)?,
                offsets: part("offset", groups, Dtype::F16)?,
            })
        })
    }

    /// The rows of `parts`, each part's as `native` makes them by its name, all
    /// its rows and the run wanted of them.
    fn planes(
        &self,
        format: &'static QuantFormat,
        parts: &[(&str, u32)],
        columns: u32,
        native: impl Fn(&str, u32, Range<u32>) -> Result<Vec<u8>>,
    ) -> Result<Planes> {
        let rows = parts.iter().map(|&(_, rows)| rows).sum();
        let planes = Planes::empty(self.device, format, rows, columns)?;
        let mut filled = 0;
        for &(stem, rows) in parts {
            for first in (0..rows).step_by(RUN as usize) {
                let run = first..rows.min(first + RUN);
                let place = planes.rows_in(filled + run.start..filled + run.end)?;
                place.fill(self.device, &native(stem, rows, run)?)?;
            }
            filled += rows;
        }
        Ok(planes)
    }

    fn floats(&self, name: &str, shape: &[u32]) -> Result<Floats> {
        let bytes = self.bf16(name, shape)?;
        let (&columns, outer) = shape.split_last().expect("a tensor has a dimension");
        Ok(Floats {
            dtype: TensorType::BF16,
            rows: outer.iter().product(),
            columns,
            buffer: self.device.buffer_with(bytes)?,
        })
    }

    fn bf16(&self, name: &str, shape: &[u32]) -> Result<&[u8]> {
        self.bytes(name, shape, Dtype::Bf16)
    }

    fn bytes(&self, name: &str, shape: &[u32], dtype: Dtype) -> Result<&[u8]> {
        let shape: Vec<usize> = shape.iter().map(|&n| n as usize).collect();
        let tensor = self.file.tensor(name, &shape)?;
        if tensor.dtype != dtype {
            return Err(ModelError::TensorType {
                name: name.to_owned(),
                dtype: tensor.dtype.name(),
                wanted: dtype.name(),
            });
        }
        Ok(tensor.bytes)
    }
}

/// The bytes of the rows `run` of the `rows` in `bytes`.
fn rows_of(bytes: &[u8], rows: u32, run: Range<u32>) -> &[u8] {
    let row_bytes = bytes.len() / rows as usize;
    &bytes[run.start as usize * row_bytes..run.end as usize * row_bytes]
}
