//! RMS normalization.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/Normalization.cpp (Apache-2.0; see NOTICE). Changes: only fp32 and bf16
//! weights over bf16 rows.

use splash_gguf::TensorType;
use splash_metal::{Buffer, CommandGraph, PipelineKey, Size3};

use super::{GROUP_THREADS, dispatch};
use crate::qwen4::weights::Floats;

/// The staged kernel's limits; it normalizes a row on more threads.
const STAGED_ROWS: u32 = 64;
const STAGED_WIDTH: u32 = 2048;
const STAGED_THREADS: u32 = 1024;

/// Normalizes `rows` bf16 rows of the weight's width.
pub fn rms_norm(
    graph: &mut CommandGraph,
    input: &Buffer,
    weight: &Floats,
    output: &Buffer,
    rows: u32,
) {
    let width = weight.columns;
    let staged = rows <= STAGED_ROWS && width <= STAGED_WIDTH && width.is_multiple_of(4);
    let (name, threads) = if staged {
        ("norm_rms_staged", STAGED_THREADS)
    } else {
        ("norm_rms", GROUP_THREADS)
    };
    let suffix = if weight.dtype == TensorType::F32 {
        "_f32"
    } else {
        ""
    };
    graph.push(dispatch(
        PipelineKey::new(format!("{name}{suffix}")),
        vec![input.clone(), weight.buffer.clone(), output.clone()],
        &width,
        Size3::new(rows, 1, 1),
        threads,
    ));
}
