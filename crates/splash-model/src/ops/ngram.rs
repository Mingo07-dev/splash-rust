//! The n-gram embedding: gathered rows gate a value into each residual
//! stream, directly and through a dilated causal convolution.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/NgramEmbedding.cpp (Apache-2.0; see NOTICE). Changes: a decode step's
//! histories are moved on by a commit, a prompt's by its convolution.

use splash_metal::{Buffer, CommandGraph, PipelineKey, Size3};

use super::{GROUP_THREADS, dispatch, lane_bindings};
use crate::qwen4::Dimensions;
use crate::qwen4::ple::PleStep;
use crate::qwen4::weights::PleWeights;

/// `NgramEmbeddingParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct NgramParams {
    rows: u32,
    hidden: u32,
    streams: u32,
    taps: u32,
    dilation: u32,
    write_history: u32,
    tree: u32,
    sequences: u32,
    fold_rows: u32,
}

const _: () = assert!(size_of::<NgramParams>() == 36);

impl NgramParams {
    fn new(dims: &Dimensions, step: &PleStep) -> Self {
        Self {
            rows: step.block.rows(),
            hidden: dims.hidden,
            streams: dims.streams,
            taps: dims.conv_taps,
            dilation: dims.ple_ngram,
            write_history: 0,
            tree: 0,
            sequences: step.lanes.len() as u32,
            fold_rows: 0,
        }
    }
}

/// Gates the bf16 `value` rows by how `key` (bf16) and the streams agree:
/// into f32 `gated`, and normalized into the step's convolution input.
#[allow(clippy::too_many_arguments)]
pub fn ngram_gate(
    graph: &mut CommandGraph,
    dims: &Dimensions,
    weights: &PleWeights,
    step: &PleStep,
    key: &Buffer,
    value: &Buffer,
    streams: &Buffer,
    gated: &Buffer,
) {
    let buffers = [
        key,
        value,
        streams,
        &weights.key_norm.buffer,
        &weights.query_norm.buffer,
        &weights.convolution_norm.buffer,
        gated,
        &step.convolution_input,
    ];
    graph.push(dispatch(
        PipelineKey::new("ngram_embedding_gate"),
        buffers.map(Buffer::clone).to_vec(),
        &NgramParams::new(dims, step),
        Size3::linear(step.block.rows()),
        GROUP_THREADS,
    ));
}

/// Adds `gated` and the activated convolution of the step's inputs, each
/// lane's after its history, to the streams. A prompt's next history is written
/// too.
pub fn ngram_convolution(
    graph: &mut CommandGraph,
    dims: &Dimensions,
    weights: &PleWeights,
    step: &PleStep,
    gated: &Buffer,
    streams: &Buffer,
) {
    let prompt = step.block.is_prompt();
    let mut buffers = vec![step.convolution_input.clone()];
    buffers.extend(histories(step, |l| &l.history));
    // Not written after a decode step's rows: the commit does.
    buffers.extend(histories(step, |l| &l.next_history));
    buffers.extend([
        weights.convolution.buffer.clone(),
        gated.clone(),
        streams.clone(),
        step.block.lane_rows.clone(),
        step.block.tree.clone(),
    ]);
    let params = NgramParams {
        tree: u32::from(!prompt),
        write_history: u32::from(prompt),
        ..NgramParams::new(dims, step)
    };
    // The history is written by rows past the last.
    let past = if prompt { dims.ple_history_rows() } else { 0 };
    graph.push(dispatch(
        PipelineKey::new("ngram_embedding_conv"),
        buffers,
        &params,
        Size3::new(
            step.block.most_rows() + past,
            channel_groups(dims),
            params.sequences,
        ),
        GROUP_THREADS,
    ));
}

/// Writes each lane's next history: the last rows of its history and then the
/// inputs of the rows in its path, a u32 mask a lane.
pub fn ngram_commit(graph: &mut CommandGraph, dims: &Dimensions, step: &PleStep, paths: &Buffer) {
    let mut buffers = vec![step.convolution_input.clone()];
    buffers.extend(histories(step, |l| &l.history));
    buffers.extend(histories(step, |l| &l.next_history));
    buffers.extend([paths.clone(), step.block.lane_rows.clone()]);
    let params = NgramParams {
        write_history: 1,
        ..NgramParams::new(dims, step)
    };
    graph.push(dispatch(
        PipelineKey::new("ngram_embedding_commit"),
        buffers,
        &params,
        Size3::new(
            dims.ple_history_rows(),
            channel_groups(dims),
            params.sequences,
        ),
        GROUP_THREADS,
    ));
}

fn channel_groups(dims: &Dimensions) -> u32 {
    dims.stream_width().div_ceil(GROUP_THREADS)
}

fn histories(
    step: &PleStep,
    of_lane: fn(&crate::qwen4::ple::PleLaneStep) -> &Buffer,
) -> [Buffer; super::MAX_LANES] {
    let buffers: Vec<Buffer> = step.lanes.iter().map(|l| of_lane(l).clone()).collect();
    lane_bindings(&buffers)
}
