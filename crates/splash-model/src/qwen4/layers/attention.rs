//! The attention mixer: one fused projection in, the gated attention over the
//! lanes' pages, one projection out, and the indexer's keys on the side.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/PagedAttention.cpp and the attention part of its Qwen4 graph
//! (Apache-2.0; see NOTICE).

use splash_gguf::TensorType;
use splash_metal::{Buffer, CommandGraph, Device, Storage};

use crate::ops::{
    ATTENTION_PACKED, AttentionScratch, Input, LinearOps, LinearScratch, ScratchSize, Target,
    attention_decode, float_projection, indexer_pool,
};
use crate::qwen4::Dimensions;
use crate::qwen4::kv::KvStep;
use crate::qwen4::weights::{AttentionWeights, Planes};
use crate::selection::LANE_ROWS;
use crate::{ModelError, Result};

/// What the attention layers of one command graph share.
#[derive(Clone, Debug)]
pub struct AttentionLayerScratch {
    rows: u32,
    /// Queries with their gate, keys and values of each row,
    /// [`ATTENTION_PACKED`] columns.
    pub packed: Buffer,
    /// The rows the output projection takes.
    pub hidden: Buffer,
    attention: AttentionScratch,
    linear: LinearScratch,
}

/// The `index`-th of the attention layers.
#[derive(Clone, Copy, Debug)]
pub struct AttentionLayer<'a> {
    pub dims: &'a Dimensions,
    pub weights: &'a AttentionWeights,
    pub index: u32,
    pub linear: LinearOps,
}

impl AttentionLayer<'_> {
    /// Scratch for steps of up to `lanes` lanes, and `rows` rows in all, of
    /// any layer shaped like this one.
    pub fn scratch(
        &self,
        device: &Device,
        lanes: usize,
        rows: u32,
    ) -> Result<AttentionLayerScratch> {
        let mut linear = ScratchSize::default();
        for rows in 1..=rows {
            for (segments, columns) in [
                (&self.packed()[..], ATTENTION_PACKED),
                (&[&self.weights.output], self.weights.output.rows),
            ] {
                linear = linear.max(self.linear.scratch_size(segments, columns, rows)?);
            }
        }
        let held = rows.next_multiple_of(LANE_ROWS) as usize;
        // Shared, so that tests can read them.
        let bf16 = |columns: u32| device.buffer(held * columns as usize * 2, Storage::Shared);
        Ok(AttentionLayerScratch {
            rows,
            packed: bf16(ATTENTION_PACKED)?,
            hidden: bf16(self.weights.output.columns)?,
            attention: AttentionScratch::new(device, lanes)?,
            linear: LinearScratch::new(device, linear)?,
        })
    }

    /// `output = mixer(input)` for the step's bf16 rows, after the step's
    /// [`KvStep::rope_tables`]. From three rows on both must hold whole lanes
    /// of [`LANE_ROWS`] rows.
    pub fn decode(
        &self,
        graph: &mut CommandGraph,
        step: &KvStep,
        input: &Buffer,
        output: &Buffer,
        scratch: &AttentionLayerScratch,
    ) -> Result<()> {
        let rows = step.block.rows();
        if rows > scratch.rows {
            return Err(ModelError::Unsupported(
                "an attention step over its scratch".into(),
            ));
        }
        let bf16 = |buffer, columns| Target {
            buffer,
            dtype: TensorType::BF16,
            columns,
        };
        let raw_keys = step.layer_keys(&step.raw_keys, self.index)?;
        let key = &self.weights.indexer_key;
        float_projection(graph, key, input, bf16(&raw_keys, key.rows), rows)?;
        indexer_pool(graph, self.weights, self.index, step)?;

        let AttentionLayerScratch {
            packed,
            hidden,
            attention,
            linear,
            ..
        } = scratch;
        self.linear.project(
            graph,
            &self.packed(),
            Input::Rows(input),
            bf16(packed, ATTENTION_PACKED),
            rows,
            linear,
        )?;
        let last = [&self.weights.output];
        let tabulated = self.linear.takes_table(&last, rows)?;
        attention_decode(
            graph,
            self.weights,
            self.index,
            self.dims.indexer_tokens / self.dims.block_tokens,
            step,
            packed,
            hidden,
            tabulated.then_some(linear),
            attention,
        )?;
        let hidden = if tabulated {
            Input::Table
        } else {
            Input::Rows(hidden)
        };
        self.linear.project(
            graph,
            &last,
            hidden,
            bf16(output, self.weights.output.rows),
            rows,
            linear,
        )
    }

    /// The projections side by side in a packed row.
    fn packed(&self) -> [&Planes; 3] {
        let w = self.weights;
        [&w.query_gate, &w.key, &w.value]
    }
}
