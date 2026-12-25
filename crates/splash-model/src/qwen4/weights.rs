//! Weights of a GGUF in GPU buffers: quantized rows repacked into planes,
//! float rows as the kernels read them.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/model/GgufImage.cpp and GgufPreparation.cpp (Apache-2.0; see
//! NOTICE). Changes: only the fused tensors M6 Cyber stores, each loaded into
//! a buffer of its own instead of a planned layer image.

use std::ops::Range;

use splash_gguf::{GgufFile, TensorType, TensorView, dequantize_to_vec};
use splash_metal::{Buffer, CommandGraph, Device, Dispatch, Grid, PipelineKey, Size3, Storage};

use super::Dimensions;
use crate::float::{bf16_bits, bf16_exact};
use crate::quant::{GROUP, QuantFormat, TILE_ROWS};
use crate::{ModelError, Result};

/// Alignment of an image's sections.
const SECTION: usize = 16 * 1024;
const REPACK_THREADS: u32 = 64;

/// A projection of `columns` inputs to `rows` outputs in the planes of its
/// format.
#[derive(Clone, Debug)]
pub struct Planes {
    pub format: &'static QuantFormat,
    pub rows: u32,
    pub columns: u32,
    pub plane0: Buffer,
    pub plane1: Option<Buffer>,
    pub meta: Buffer,
}

impl Planes {
    /// Weights as stored, `rows` of them in `native`, in the planes of `format`.
    pub fn repacked(
        device: &Device,
        format: &'static QuantFormat,
        rows: u32,
        columns: u32,
        native: &[u8],
    ) -> Result<Self> {
        if !rows.is_multiple_of(TILE_ROWS) || !columns.is_multiple_of(format.meta_groups * GROUP) {
            return Err(ModelError::Unsupported(format!(
                "{rows} x {columns} weights do not fill {} tiles",
                format.name
            )));
        }
        let layout = format.layout(rows, columns);
        let plane1_at = layout.plane0.next_multiple_of(SECTION);
        let meta_at = plane1_at + layout.plane1.next_multiple_of(SECTION);
        let offset = |at: usize| {
            u32::try_from(at)
                .map_err(|_| ModelError::Unsupported("a projection over 4 GiB".to_owned()))
        };
        let params = RepackParams {
            rows,
            input_size: columns,
            fmt: format.id,
            src_row_bytes: offset(native.len() / rows as usize)?,
            dst_plane1: offset(plane1_at)?,
            dst_meta: offset(meta_at)?,
        };
        let image = device.buffer(meta_at + layout.meta, Storage::Private)?;
        let mut graph = CommandGraph::new();
        graph.push(Dispatch {
            pipeline: PipelineKey::new("gguf_repack_apple7_8"),
            buffers: vec![device.buffer_with(native)?, image.clone()],
            params: Some(Dispatch::params_bytes(&params)),
            addressed: Vec::new(),
            grid: Grid::Threadgroups(Size3::linear(
                (rows * (columns / GROUP)).div_ceil(REPACK_THREADS),
            )),
            threads_per_group: Size3::linear(REPACK_THREADS),
        });
        device.run(&graph)?;
        Ok(Self {
            format,
            rows,
            columns,
            plane0: image.view(0, layout.plane0)?,
            plane1: (layout.plane1 > 0)
                .then(|| image.view(plane1_at, layout.plane1))
                .transpose()?,
            meta: image.view(meta_at, layout.meta)?,
        })
    }

    /// The weights of the outputs in `kept`: whole tiles.
    pub fn rows_in(&self, kept: Range<u32>) -> Result<Self> {
        let Range { start, end } = kept;
        let whole = start.is_multiple_of(TILE_ROWS) && end.is_multiple_of(TILE_ROWS);
        if !whole || start >= end || end > self.rows {
            return Err(ModelError::Unsupported(format!(
                "outputs {start} to {end} of {}",
                self.rows
            )));
        }
        // Each plane holds the tiles in turn, all of one size.
        let rows = end - start;
        let at = self.format.layout(start, self.columns);
        let held = self.format.layout(rows, self.columns);
        let plane1 = self.plane1.as_ref();
        Ok(Self {
            format: self.format,
            rows,
            columns: self.columns,
            plane0: self.plane0.view(at.plane0, held.plane0)?,
            plane1: plane1
                .map(|plane| plane.view(at.plane1, held.plane1))
                .transpose()?,
            meta: self.meta.view(at.meta, held.meta)?,
        })
    }

    /// What binds as plane1: formats without one bind plane0 again.
    pub fn plane1_slot(&self) -> Buffer {
        self.plane1.as_ref().unwrap_or(&self.plane0).clone()
    }
}

/// `rows` x `columns` values of a float type.
#[derive(Clone, Debug)]
pub struct Floats {
    /// F32 or BF16.
    pub dtype: TensorType,
    pub rows: u32,
    pub columns: u32,
    pub buffer: Buffer,
}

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

/// A gated MLP; the routed experts' rows follow each other in one projection.
#[derive(Clone, Debug)]
pub struct MlpWeights {
    pub gate: Planes,
    pub up: Planes,
    pub down: Planes,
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

/// The order a tensor's rows are read in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Order {
    Stored,
    /// Rows from `from` on belong to value heads of `head_rows` rows, stored
    /// as one repeat of all key heads after another and read grouped by key
    /// head.
    ValueHeads {
        from: u32,
        head_rows: u32,
    },
}

/// Rows `[first, first + rows)` of a tensor of `tensor_rows`.
struct RowRange<'a> {
    tensor: &'a str,
    tensor_rows: u32,
    first: u32,
    rows: u32,
    order: Order,
}

impl<'a> RowRange<'a> {
    fn whole(tensor: &'a str, rows: u32) -> Self {
        Self {
            tensor,
            tensor_rows: rows,
            first: 0,
            rows,
            order: Order::Stored,
        }
    }

    fn part(tensor: &'a str, tensor_rows: u32, first: u32, rows: u32) -> Self {
        Self {
            tensor,
            tensor_rows,
            first,
            rows,
            order: Order::Stored,
        }
    }

    fn ordered(mut self, order: Order) -> Self {
        self.order = order;
        self
    }
}

/// How a float tensor reaches its kernel.
#[derive(Clone, Copy)]
enum FloatAs {
    /// Widened (a quantized tensor dequantized) to F32.
    F32,
    /// BF16; an error where that rounds a value.
    Bf16,
    /// BF16 where that is exact, else F32.
    Narrowest,
}

pub struct WeightLoader<'a> {
    device: &'a Device,
    file: &'a GgufFile,
    dims: &'a Dimensions,
}

impl<'a> WeightLoader<'a> {
    pub fn new(device: &'a Device, file: &'a GgufFile, dims: &'a Dimensions) -> Self {
        Self { device, file, dims }
    }

    /// The token embedding's rows as stored, which `gguf_embed_iq4nl` gathers.
    pub fn embedding(&self) -> Result<Buffer> {
        let name = "token_embd.weight";
        let tensor = self.tensor(name, self.dims.vocabulary, self.dims.hidden)?;
        if tensor.dtype != TensorType::IQ4_NL {
            return Err(unloadable(&tensor, "embedding rows"));
        }
        Ok(self.device.buffer_with(tensor.bytes)?)
    }

    pub fn head(&self) -> Result<HeadWeights> {
        let d = self.dims;
        let stem = "output_hc";
        let down = self.planes(&whole_name(stem, "down"), d.hyper_rank, d.stream_width())?;
        Ok(HeadWeights {
            hyper: self.hyper(stem, down, None)?,
            output: self.planes("output.weight", d.vocabulary, d.hidden)?,
        })
    }

    /// The head over these `tokens` alone, in their order: whole tiles.
    pub fn head_of(&self, tokens: &[u32]) -> Result<Planes> {
        let rows = |&token| RowRange::part("output.weight", self.dims.vocabulary, token, 1);
        let rows: Vec<_> = tokens.iter().map(rows).collect();
        self.plane_parts(&rows, self.dims.hidden)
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
        let down = self.plane_rows(range(0, rank), width)?;
        let inject = self.float_rows(range(rank, streams), width, FloatAs::F32)?;
        self.hyper(stem, down, Some(inject))
    }

    fn hyper(&self, stem: &str, down: Planes, inject: Option<Floats>) -> Result<HyperWeights> {
        let width = self.dims.stream_width();
        Ok(HyperWeights {
            norm: self.norm(&whole_name(stem, "norm"), width)?,
            down,
            up: self.planes(&whole_name(stem, "up"), width, self.dims.hyper_rank)?,
            inject,
        })
    }

    fn attention(&self, p: &str) -> Result<AttentionWeights> {
        let d = self.dims;
        let indexer = |name: &str, rows| {
            let tensor = format!("{p}indexer.{name}.weight");
            self.float_rows(RowRange::whole(&tensor, rows), d.hidden, FloatAs::Narrowest)
        };
        let norm = |name: &str, width| self.norm(&format!("{p}{name}.weight"), width);
        Ok(AttentionWeights {
            query_gate: self.planes(
                &format!("{p}attn_q.weight"),
                2 * d.attention_width(),
                d.hidden,
            )?,
            key: self.planes(&format!("{p}attn_k.weight"), d.kv_width(), d.hidden)?,
            value: self.planes(&format!("{p}attn_v.weight"), d.kv_width(), d.hidden)?,
            query_norm: norm("attn_q_norm", d.head)?,
            key_norm: norm("attn_k_norm", d.head)?,
            output: self.planes(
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
        let value_rows = |from| Order::ValueHeads {
            from,
            head_rows: d.gdn_head,
        };
        let per_head = Order::ValueHeads {
            from: 0,
            head_rows: 1,
        };

        let fused = format!("{p}attn_qkv_gate.weight");
        let fused_rows = |first, rows| RowRange::part(&fused, qkv + values, first, rows);
        let beta_alpha = format!("{p}ssm_beta_alpha.weight");
        let head_rows =
            |first| RowRange::part(&beta_alpha, 2 * heads, first, heads).ordered(per_head);
        let keys = 2 * d.gdn_key_width();
        Ok(GdnWeights {
            qkv: self.plane_rows(fused_rows(0, qkv).ordered(value_rows(keys)), d.hidden)?,
            gate: self.plane_rows(fused_rows(qkv, values).ordered(value_rows(0)), d.hidden)?,
            beta_alpha: self.plane_parts(&[head_rows(0), head_rows(heads)], d.hidden)?,
            convolution: self.float_rows(
                RowRange::whole(&format!("{p}ssm_conv1d.weight"), qkv).ordered(value_rows(keys)),
                d.conv_taps,
                FloatAs::Bf16,
            )?,
            a: self.float_rows(
                RowRange::whole(&format!("{p}ssm_a"), heads).ordered(per_head),
                1,
                FloatAs::F32,
            )?,
            dt_bias: self.float_rows(
                RowRange::whole(&format!("{p}ssm_dt.bias"), heads).ordered(per_head),
                1,
                FloatAs::Bf16,
            )?,
            norm: self.norm(&format!("{p}ssm_norm.weight"), d.gdn_head)?,
            output: self.planes(&format!("{p}ssm_out.weight"), d.hidden, values)?,
        })
    }

    fn moe(&self, p: &str) -> Result<MoeWeights> {
        let d = self.dims;
        let mlp = |suffix: &str, count: u32| -> Result<MlpWeights> {
            let name = |part: &str| format!("{p}ffn_{part}_{suffix}.weight");
            Ok(MlpWeights {
                gate: self.planes(&name("gate"), count * d.expert_width, d.hidden)?,
                up: self.planes(&name("up"), count * d.expert_width, d.hidden)?,
                down: self.planes(&name("down"), count * d.hidden, d.expert_width)?,
            })
        };
        let gate = |name: &str, rows, load| {
            let tensor = format!("{p}{name}.weight");
            self.float_rows(RowRange::whole(&tensor, rows), d.hidden, load)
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
            key: self.planes(&format!("{p}ple_key.weight"), streams, d.ple_width())?,
            value: self.planes(&format!("{p}ple_value.weight"), d.hidden, d.ple_width())?,
            key_norm: self.norm(&format!("{p}ple_norm_key.weight"), streams)?,
            query_norm: self.norm(&format!("{p}ple_norm_query.weight"), streams)?,
            convolution_norm: self.norm(&format!("{p}ple_norm_conv.weight"), streams)?,
            convolution: self.float_rows(
                RowRange::whole(&format!("{p}ple_conv1d.weight"), streams),
                d.conv_taps,
                FloatAs::F32,
            )?,
        })
    }

    fn norm(&self, name: &str, width: u32) -> Result<Floats> {
        self.float_rows(RowRange::whole(name, 1), width, FloatAs::F32)
    }

    fn planes(&self, name: &str, rows: u32, columns: u32) -> Result<Planes> {
        self.plane_rows(RowRange::whole(name, rows), columns)
    }

    fn plane_rows(&self, range: RowRange<'_>, columns: u32) -> Result<Planes> {
        self.plane_parts(&[range], columns)
    }

    /// The rows of `parts` one after another, repacked into one projection.
    fn plane_parts(&self, parts: &[RowRange<'_>], columns: u32) -> Result<Planes> {
        let first = self.tensor(parts[0].tensor, parts[0].tensor_rows, columns)?;
        let format =
            QuantFormat::of(first.dtype).ok_or_else(|| unloadable(&first, "a projection"))?;
        let mut native = Vec::new();
        for part in parts {
            let tensor = self.tensor(part.tensor, part.tensor_rows, columns)?;
            if tensor.dtype != first.dtype {
                return Err(unloadable(&tensor, first.dtype.name()));
            }
            self.append_rows(&tensor, part, &mut native);
        }
        let rows = parts.iter().map(|p| p.rows).sum();
        Planes::repacked(self.device, format, rows, columns, &native)
    }

    fn float_rows(&self, range: RowRange<'_>, columns: u32, load: FloatAs) -> Result<Floats> {
        let tensor = self.tensor(range.tensor, range.tensor_rows, columns)?;
        let mut native = Vec::new();
        self.append_rows(&tensor, &range, &mut native);
        let values = dequantize_to_vec(tensor.dtype, &native)?;
        let exact = || values.iter().all(|&v| bf16_exact(v));
        let narrow = match load {
            FloatAs::F32 => false,
            FloatAs::Narrowest => exact(),
            FloatAs::Bf16 if exact() => true,
            FloatAs::Bf16 => return Err(ModelError::InexactBf16(range.tensor.to_owned())),
        };
        let (dtype, buffer) = if narrow {
            let bits: Vec<u16> = values.iter().map(|&v| bf16_bits(v)).collect();
            (TensorType::BF16, self.device.buffer_with(&bits)?)
        } else {
            (TensorType::F32, self.device.buffer_with(&values)?)
        };
        Ok(Floats {
            dtype,
            rows: range.rows,
            columns,
            buffer,
        })
    }

    fn append_rows(&self, tensor: &TensorView<'_>, range: &RowRange<'_>, to: &mut Vec<u8>) {
        let row_bytes = tensor.bytes.len() / range.tensor_rows as usize;
        to.reserve(range.rows as usize * row_bytes);
        for row in 0..range.rows {
            let source =
                range.first + source_row(range.order, self.dims.gdn_key_heads, range.rows, row);
            let at = source as usize * row_bytes;
            to.extend_from_slice(&tensor.bytes[at..at + row_bytes]);
        }
    }

    /// The tensor `name`, which holds `rows` rows of `columns` values.
    fn tensor(&self, name: &str, rows: u32, columns: u32) -> Result<TensorView<'a>> {
        let tensor = self
            .file
            .tensor(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_owned()))?;
        let elements: u64 = tensor.dims.iter().product();
        // A block spans the first dimension, so blocks only divide into rows
        // of that length.
        let whole_rows = tensor.dtype.block_size() == 1 || tensor.dims[0] == u64::from(columns);
        if elements != u64::from(rows) * u64::from(columns) || !whole_rows {
            return Err(ModelError::Shape {
                name: name.to_owned(),
                expected: format!("{rows} x {columns}"),
                found: format!("{:?}", tensor.dims),
            });
        }
        Ok(tensor)
    }
}

/// `GgufRepackParams` (abi/GgufRepack.h).
#[repr(C)]
#[derive(Clone, Copy)]
struct RepackParams {
    rows: u32,
    input_size: u32,
    fmt: u32,
    src_row_bytes: u32,
    dst_plane1: u32,
    dst_meta: u32,
}

fn whole_name(stem: &str, part: &str) -> String {
    format!("{stem}_{part}.weight")
}

fn unloadable(tensor: &TensorView<'_>, wanted: &'static str) -> ModelError {
    ModelError::TensorType {
        name: tensor.name.to_owned(),
        dtype: tensor.dtype.name(),
        wanted,
    }
}

/// The stored row of row `row` of a range of `rows`.
fn source_row(order: Order, key_heads: u32, rows: u32, row: u32) -> u32 {
    match order {
        Order::ValueHeads { from, head_rows } if row >= from => {
            let repeats = (rows - from) / head_rows / key_heads;
            let head = (row - from) / head_rows;
            // The kernels read head `key * repeats + repeat`; the file stores
            // it at `repeat * key_heads + key`.
            let stored = head % repeats * key_heads + head / repeats;
            from + stored * head_rows + (row - from) % head_rows
        }
        _ => row,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_heads_are_read_grouped_by_key_head() {
        let order = Order::ValueHeads {
            from: 0,
            head_rows: 1,
        };
        let read: Vec<u32> = (0..32).map(|r| source_row(order, 16, 32, r)).collect();
        assert_eq!(read[..4], [0, 16, 1, 17]);
        let mut all = read.clone();
        all.sort_unstable();
        assert_eq!(all, (0..32).collect::<Vec<_>>());
    }

    #[test]
    fn rows_before_the_value_heads_stay_in_place() {
        let order = Order::ValueHeads {
            from: 4096,
            head_rows: 128,
        };
        let at = |row| source_row(order, 16, 8192, row);
        assert_eq!((at(0), at(4095), at(4096 + 5)), (0, 4095, 4096 + 5));
        // Head 1 is key head 0's second repeat, stored as head 16.
        assert_eq!(at(4096 + 128 + 5), 4096 + 16 * 128 + 5);
        assert_eq!(at(8191), 8191);
    }
}
