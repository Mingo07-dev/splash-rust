//! The attention mixer: one fused projection in, the gated attention over the
//! lanes' pages, one projection out, and the indexer's keys on the side.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/PagedAttention.cpp and the attention part of its Qwen4 graph
//! (Apache-2.0; see NOTICE).

use splash_metal::{Buffer, CommandGraph, Device};

use super::{Rows, linear_scratch, over_scratch};
use crate::Result;
use crate::ops::{
    ATTENTION_PACKED, AttentionScratch, Input, LinearOps, LinearScratch, Target, attention_rows,
    float_projection, indexer_pool, indexer_prompt,
};
use crate::qwen4::Dimensions;
use crate::qwen4::kv::KvStep;
use crate::qwen4::weights::{AttentionWeights, Planes};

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
    /// Scratch for steps of up to `lanes` lanes, and `rows` rows in all, or
    /// prompts of as many, of any of `layers`.
    pub fn scratch(
        layers: &[Self],
        device: &Device,
        lanes: usize,
        rows: u32,
    ) -> Result<AttentionLayerScratch> {
        let projections = layers.iter().flat_map(|l| {
            let output = &l.weights.output;
            [
                (l.linear, l.packed().to_vec(), ATTENTION_PACKED),
                (l.linear, vec![output], output.rows),
            ]
        });
        let output = &layers[0].weights.output;
        let held = Rows { device, rows };
        Ok(AttentionLayerScratch {
            rows,
            packed: held.bf16(ATTENTION_PACKED)?,
            hidden: held.bf16(output.columns)?,
            attention: AttentionScratch::new(device, lanes, rows)?,
            linear: linear_scratch(device, projections, rows)?,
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
        over_scratch("an attention step", rows, scratch.rows)?;
        let raw_keys = step.layer_keys(&step.raw_keys, self.index)?;
        let key = &self.weights.indexer_key;
        float_projection(graph, key, input, Target::bf16(&raw_keys, key.rows), rows)?;
        if step.block.is_prompt() {
            indexer_prompt(graph, self.weights, self.index, step)?;
        } else {
            indexer_pool(graph, self.weights, self.index, step)?;
        }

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
            Target::bf16(packed, ATTENTION_PACKED),
            rows,
            linear,
        )?;
        let last = [&self.weights.output];
        let tabulated = self.linear.takes_table(&last, rows)?;
        attention_rows(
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
            Target::bf16(output, self.weights.output.rows),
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
