//! RMS normalization, and that by mean and variance.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee) and, for the
//! epsilon of 1e-5, 1.9.1-m1.1 (353ce8f3), runtime/ops/Normalization.cpp
//! (Apache-2.0; see NOTICE). Changes: of the RMS norms only fp32 and bf16
//! weights over bf16 rows, the fp32 ones with an epsilon of 1e-6 alone.

use splash_gguf::TensorType;
use splash_metal::{Buffer, CommandGraph, PipelineKey, Size3};

use super::{GROUP_THREADS, StreamRows, dispatch};
use crate::planes::Floats;
use crate::vision::weights::LayerNormWeights;

/// The staged kernel's limits; it normalizes a row on more threads.
const STAGED_ROWS: u32 = 64;
const STAGED_WIDTH: u32 = 2048;
const STAGED_THREADS: u32 = 1024;

/// What the kernels add to a mean of squares.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NormEpsilon {
    /// 1e-6.
    #[default]
    E6,
    /// 1e-5.
    E5,
}

impl NormEpsilon {
    pub fn of(value: f64) -> Option<Self> {
        [Self::E6, Self::E5]
            .into_iter()
            .find(|e| e.value() == value)
    }

    pub fn value(self) -> f64 {
        match self {
            Self::E6 => 1e-6,
            Self::E5 => 1e-5,
        }
    }

    /// What it adds to a kernel's name.
    pub(super) fn suffix(self) -> &'static str {
        match self {
            Self::E6 => "",
            Self::E5 => "_e5",
        }
    }
}

/// Normalizes `rows` bf16 rows of the weight's width.
pub fn rms_norm(
    graph: &mut CommandGraph,
    input: &Buffer,
    weight: &Floats,
    output: &Buffer,
    rows: u32,
) {
    rms_norm_with(graph, NormEpsilon::E6, input, weight, output, rows);
}

/// [`rms_norm`] by another epsilon.
pub fn rms_norm_with(
    graph: &mut CommandGraph,
    epsilon: NormEpsilon,
    input: &Buffer,
    weight: &Floats,
    output: &Buffer,
    rows: u32,
) {
    let width = weight.columns;
    let staged = epsilon == NormEpsilon::E6
        && rows <= STAGED_ROWS
        && width <= STAGED_WIDTH
        && width.is_multiple_of(4);
    let (name, threads) = if staged {
        ("norm_rms_staged", STAGED_THREADS)
    } else {
        ("norm_rms", GROUP_THREADS)
    };
    let dtype = if weight.dtype == TensorType::F32 {
        "_f32"
    } else {
        ""
    };
    graph.push(dispatch(
        PipelineKey::new(format!("{name}{}{dtype}", epsilon.suffix())),
        vec![input.clone(), weight.buffer.clone(), output.clone()],
        &width,
        Size3::new(rows, 1, 1),
        threads,
    ));
}

/// `LayerNormParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct LayerNormParams {
    width: u32,
    epsilon: f32,
}

/// Normalizes the rows of an fp32 residual stream by their mean and variance to
/// bf16 rows.
pub fn layer_norm(
    graph: &mut CommandGraph,
    stream: StreamRows<'_>,
    weights: &LayerNormWeights,
    epsilon: f32,
    output: &Buffer,
) {
    push_layer_norm(graph, "norm_layer", stream, weights, epsilon, output);
}

/// [`layer_norm`] in place, fp32.
pub fn layer_norm_stream(
    graph: &mut CommandGraph,
    stream: StreamRows<'_>,
    weights: &LayerNormWeights,
    epsilon: f32,
) {
    let output = stream.buffer;
    push_layer_norm(graph, "norm_layer_f32", stream, weights, epsilon, output);
}

fn push_layer_norm(
    graph: &mut CommandGraph,
    kernel: &'static str,
    stream: StreamRows<'_>,
    weights: &LayerNormWeights,
    epsilon: f32,
    output: &Buffer,
) {
    let LayerNormWeights { weight, bias } = weights;
    graph.push(dispatch(
        PipelineKey::new(kernel),
        [stream.buffer, weight, bias, output]
            .map(Buffer::clone)
            .to_vec(),
        &LayerNormParams {
            width: stream.width,
            epsilon,
        },
        Size3::linear(stream.rows),
        GROUP_THREADS,
    ));
}
