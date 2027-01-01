//! What the tests on real weights share.

// Each test binary uses a part.
#![allow(dead_code)]

pub mod draft;
pub mod glimmer;
pub mod nemo;
pub mod nvfp4;
pub mod prefill;
pub mod profile;
pub mod rows;
pub mod steps;
pub mod teacher;
pub mod vision;

use splash_gguf::{GgufFile, TensorType, dequantize_to_vec};
use splash_metal::{Buffer, CommandGraph, Device};
use splash_model::float::{bf16_bits, bf16_round, bf16_to_f32};
use splash_model::ops::{Input, LinearOps, LinearScratch, Target};
use splash_model::planes::Planes;
use splash_model::qwen4::dimensions::QWEN4_35B;
use splash_model::qwen4::weights::WeightLoader;
use splash_model::reference::{self, Attention, Expert, Gdn};
use splash_model::selection::RowMode;

pub const HIDDEN: usize = 2048;
/// Rounding of a long fp32 sum, relative to the magnitude of its terms.
pub const SUM_ERROR: f32 = 1e-4;
/// Rounding to bf16, relative to the value: half a step of eight bits.
pub const BF16_ERROR: f32 = 1.01 / 256.0;

pub struct M6 {
    pub device: Device,
    pub file: GgufFile,
}

impl M6 {
    pub fn open() -> Self {
        let path = std::env::var("SPLASH_RUST_M6_GGUF").expect("set SPLASH_RUST_M6_GGUF");
        Self {
            device: Device::new().unwrap(),
            file: GgufFile::open(&path).expect("the M6 GGUF opens"),
        }
    }

    pub fn loader(&self) -> WeightLoader<'_> {
        WeightLoader::new(&self.device, &self.file, &QWEN4_35B)
    }

    /// The stored rows of a tensor `columns` wide.
    pub fn stored(
        &self,
        name: &str,
        columns: usize,
        rows: impl Iterator<Item = usize>,
    ) -> Vec<f32> {
        stored(&self.file, name, columns, rows)
    }

    pub fn run(&self, build: impl FnOnce(&mut CommandGraph)) {
        let mut graph = CommandGraph::new();
        build(&mut graph);
        self.device.run(&graph).unwrap();
    }

    pub fn floats(&self, count: usize) -> Buffer {
        self.device.buffer_with(&vec![f32::NAN; count]).unwrap()
    }

    pub fn bf16(&self, count: usize) -> Buffer {
        self.device.buffer_with(&vec![0x7FC0u16; count]).unwrap()
    }

    /// `rows` rows through `segments`, in a buffer of whole lanes.
    pub fn project(
        &self,
        segments: &[&Planes],
        input: &[f32],
        rows: u32,
        dtype: TensorType,
    ) -> Vec<f32> {
        let outputs = segments.iter().map(|s| s.rows).sum();
        self.project_apart(segments, input, rows, dtype, outputs)
    }

    /// [`Self::project`] to rows `stride` columns apart, returned without what
    /// lies between them.
    pub fn project_apart(
        &self,
        segments: &[&Planes],
        input: &[f32],
        rows: u32,
        dtype: TensorType,
        stride: u32,
    ) -> Vec<f32> {
        self.project_in(RowMode::Shared, segments, input, rows, dtype, stride)
    }

    /// [`Self::project_apart`] on the tiles of `mode`.
    pub fn project_in(
        &self,
        mode: RowMode,
        segments: &[&Planes],
        input: &[f32],
        rows: u32,
        dtype: TensorType,
        stride: u32,
    ) -> Vec<f32> {
        project(
            &self.device,
            mode,
            segments,
            input,
            None,
            rows,
            dtype,
            stride,
        )
    }
}

/// The stored rows of a tensor `columns` wide.
pub fn stored(
    file: &GgufFile,
    name: &str,
    columns: usize,
    rows: impl Iterator<Item = usize>,
) -> Vec<f32> {
    let tensor = file.tensor(name).expect(name);
    let elements: u64 = tensor.dims.iter().product();
    let row_bytes = tensor.bytes.len() / (elements as usize / columns);
    let native: Vec<u8> = rows
        .flat_map(|r| &tensor.bytes[r * row_bytes..][..row_bytes])
        .copied()
        .collect();
    dequantize_to_vec(tensor.dtype, &native).unwrap()
}

/// `rows` rows through `segments` on the tiles of `mode`, by their activated
/// `gates` if there are, to rows `stride` columns apart, returned without what
/// lies between them.
#[allow(clippy::too_many_arguments)]
pub fn project(
    device: &Device,
    mode: RowMode,
    segments: &[&Planes],
    input: &[f32],
    gates: Option<&[f32]>,
    rows: u32,
    dtype: TensorType,
    stride: u32,
) -> Vec<f32> {
    let cores = device.capabilities().gpu_cores;
    let ops = LinearOps { cores, mode };
    let outputs: usize = segments.iter().map(|s| s.rows as usize).sum();
    let lanes = rows.next_multiple_of(8) as usize;
    let count = lanes * stride as usize;
    let whole_lanes = |values: &[f32], columns: u32| {
        let mut padded = values.to_vec();
        padded.resize(lanes * columns as usize, 0.0);
        device.buffer_with(&to_bf16(&padded)).unwrap()
    };
    let output = if dtype == TensorType::F32 {
        device.buffer_with(&vec![f32::NAN; count]).unwrap()
    } else {
        device.buffer_with(&vec![0x7FC0u16; count]).unwrap()
    };
    let size = ops.scratch_size(segments, stride, rows).unwrap();
    let scratch = LinearScratch::new(device, size).unwrap();
    let input = whole_lanes(input, segments[0].columns);
    let gates = gates.map(|gates| whole_lanes(gates, stride));
    let target = Target {
        buffer: &output,
        dtype,
        columns: stride,
    };
    // Twice: the second run needs the counters the first one left.
    for _ in 0..2 {
        let mut graph = CommandGraph::new();
        let input = Input::Rows(&input);
        let gates = gates.as_ref();
        ops.project_gated(&mut graph, segments, input, gates, target, rows, &scratch)
            .unwrap();
        device.run(&graph).unwrap();
    }
    let values = if dtype == TensorType::F32 {
        output.read().unwrap()
    } else {
        read_bf16(&output)
    };
    values
        .chunks_exact(stride as usize)
        .take(rows as usize)
        .flat_map(|row| &row[..outputs])
        .copied()
        .collect()
}

/// Where the scripts of `scripts/oracle` leave what they are asked for: a
/// folder of its own (`SPLASH_RUST_ORACLE`) for another file of a family than
/// the usual one.
pub fn oracle() -> String {
    let usual = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/oracle");
    std::env::var("SPLASH_RUST_ORACLE").unwrap_or_else(|_| usual.to_owned())
}

/// The first `count` ids of `scripts/oracle/dump_long.py`.
pub fn oracle_ids(count: usize) -> Vec<u32> {
    ids_of("long", count)
}

/// The first `count` ids of the long texts in the oracle's `set`.
pub fn ids_of(set: &str, count: usize) -> Vec<u32> {
    let path = format!("{}/{set}/ids.u32", oracle());
    let bytes = std::fs::read(path).expect("the ids of dump_long.py");
    let ids = bytes.as_chunks().0.iter().take(count);
    ids.map(|&id| u32::from_le_bytes(id)).collect()
}

/// `rows` deterministic rows of bf16 values in about [-scale, scale].
pub fn sample(rows: usize, columns: usize, scale: f32) -> Vec<f32> {
    (0..rows * columns)
        .map(|i| {
            let step = (i as u64 + 1) * 2_654_435_761 % 2001;
            bf16_round((step as f32 / 1000.0 - 1.0) * scale)
        })
        .collect()
}

pub fn to_bf16(values: &[f32]) -> Vec<u16> {
    values.iter().map(|&v| bf16_bits(v)).collect()
}

pub fn read_bf16(buffer: &Buffer) -> Vec<f32> {
    buffer
        .read::<u16>()
        .unwrap()
        .into_iter()
        .map(bf16_to_f32)
        .collect()
}

/// Every value within `relative` of the wanted one, plus `absolute`.
pub fn assert_close(label: &str, got: &[f32], want: &[f32], relative: f32, absolute: f32) {
    assert_eq!(got.len(), want.len(), "{label}: lengths");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let allowed = w.abs() * relative + absolute;
        assert!(
            (g - w).abs() <= allowed,
            "{label}: value {i} is {g}, wanted {w} ± {allowed}"
        );
    }
}

/// The largest error of a chunk of `width` values, relative to its norm.
pub fn relative_error(got: &[f32], want: &[f32], width: usize) -> f32 {
    assert_eq!(got.len(), want.len());
    let norm = |values: &mut dyn Iterator<Item = f32>| values.map(|x| x * x).sum::<f32>().sqrt();
    let chunks = got.chunks_exact(width).zip(want.chunks_exact(width));
    let errors = chunks.map(|(g, w)| {
        let error = norm(&mut g.iter().zip(w).map(|(g, w)| g - w));
        error / norm(&mut w.iter().copied()).max(f32::MIN_POSITIVE)
    });
    errors.fold(0.0, |most, e| if e > most || e.is_nan() { e } else { most })
}

/// `got`, a projection of `input` to `outputs` values a row, at the outputs
/// `checked`, whose weights are `dense`.
pub fn assert_projects(
    label: &str,
    got: &[f32],
    input: &[f32],
    dense: &[f32],
    outputs: usize,
    checked: &[usize],
    rounding: f32,
) {
    let columns = dense.len() / checked.len();
    let want = reference::project(input, dense, columns);
    assert_eq!(got.len() / outputs, input.len() / columns, "{label}: rows");
    for (row, want) in want.chunks_exact(checked.len()).enumerate() {
        for (&output, &(value, magnitude)) in checked.iter().zip(want) {
            let g = got[row * outputs + output];
            let allowed = value.abs() * rounding + magnitude * SUM_ERROR;
            assert!(
                (g - value).abs() <= allowed,
                "{label}: row {row}, output {output} is {g}, wanted {value} ± {allowed}"
            );
        }
    }
}

/// The stored row the kernels read as row `row`, where value heads of
/// `head_rows` rows start at `from`: 32 heads, two to a key head.
pub fn regrouped(row: usize, from: usize, head_rows: usize) -> usize {
    if row < from {
        return row;
    }
    let (head, within) = ((row - from) / head_rows, (row - from) % head_rows);
    from + (head % 2 * 16 + head / 2) * head_rows + within
}

/// The recurrence of a GDN layer by its stored tensors.
pub fn reference_gdn(m6: &M6, layer: u32) -> Gdn<'static> {
    let stored = |name: &str, columns, rows: usize, from, head_rows| {
        let rows = (0..rows).map(|r| regrouped(r, from, head_rows));
        m6.stored(&format!("blk.{layer}.{name}"), columns, rows)
    };
    Gdn {
        dims: &QWEN4_35B,
        convolution: stored("ssm_conv1d.weight", 4, 8192, 4096, 128),
        a: stored("ssm_a", 1, 32, 0, 1),
        dt_bias: stored("ssm_dt.bias", 1, 32, 0, 1),
        norm: m6.stored(&format!("blk.{layer}.ssm_norm.weight"), 128, 0..1),
    }
}

/// An attention layer by its stored tensors.
pub fn reference_attention(m6: &M6, layer: u32) -> Attention<'static> {
    let norm = |name: &str, columns| m6.stored(&format!("blk.{layer}.{name}"), columns, 0..1);
    Attention {
        dims: &QWEN4_35B,
        query_norm: norm("attn_q_norm.weight", 256),
        key_norm: norm("attn_k_norm.weight", 256),
        indexer_query_norm: norm("indexer.q_norm.weight", 128),
        indexer_key_norm: norm("indexer.k_norm.weight", 128),
    }
}

/// The expert `id` of a layer, the shared one after the routed ones, with its
/// weights in half as the kernels multiply them: exact ones are up to 7e-3
/// off. Its up projection is of the layer `up`.
pub fn reference_expert(m6: &M6, layer: u32, up: u32, id: usize) -> Expert {
    let (suffix, index) = if id == QWEN4_35B.experts as usize {
        ("shexp", 0)
    } else {
        ("exps", id)
    };
    let width = QWEN4_35B.expert_width as usize;
    let part = |layer: u32, name: &str, columns, rows: usize| {
        let name = format!("blk.{layer}.ffn_{name}_{suffix}.weight");
        let stored = m6.stored(&name, columns, index * rows..(index + 1) * rows);
        stored.into_iter().map(half_round).collect()
    };
    Expert {
        gate: part(layer, "gate", HIDDEN, width),
        up: part(up, "up", HIDDEN, width),
        down: part(layer, "down", width, HIDDEN),
    }
}

/// The nearest half, the even one on a tie.
pub fn half_round(value: f32) -> f32 {
    let exponent = value.abs().log2().floor().max(-14.0);
    let step = (exponent - 10.0).exp2();
    (value / step).round_ties_even() * step
}
