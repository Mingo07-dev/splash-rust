//! The attention mixer: one fused projection in, the gated attention over the
//! lanes' pages, one projection out, and the indexer's keys on the side.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/PagedAttention.cpp and the attention part of its Qwen4 graph
//! (Apache-2.0; see NOTICE).

use splash_metal::{Buffer, CommandGraph, Device};

use super::MixerInput;
use crate::ops::{
    ATTENTION_PACKED, AttentionScratch, BlockLists, Input, InputTable, LinearOps, LinearScratch,
    MAX_LANES, SelectionScratch, Target, attention_block_lists, attention_rows, float_projection,
    indexer_pool, indexer_project, indexer_project_pool, indexer_prompt, indexer_select,
    indexer_select_rows, prompt_score_rows,
};
use crate::planes::Planes;
use crate::qwen4::Dimensions;
use crate::qwen4::kv::KvStep;
use crate::qwen4::weights::AttentionWeights;
use crate::scratch::{Rows, linear_scratch, over_scratch};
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
    /// For lanes that outgrow the dense attention.
    pub sparse: Option<SparseScratch>,
}

/// What the block selection of a step's rows takes.
#[derive(Clone, Debug)]
pub struct SparseScratch {
    /// The rows' indexer queries and keys, fp32 as projected.
    query: Buffer,
    key: Buffer,
    pub selection: SelectionScratch,
    pub lists: BlockLists,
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
    /// Scratch for steps of up to `lanes` lanes of up to `tokens` tokens, and
    /// `rows` rows in all, or prompts of as many, of any of `layers`.
    pub fn scratch(
        layers: &[Self],
        device: &Device,
        lanes: usize,
        rows: u32,
        tokens: u32,
    ) -> Result<AttentionLayerScratch> {
        let projections = layers.iter().flat_map(|l| {
            let output = &l.weights.output;
            [
                (l.linear, l.packed().to_vec(), ATTENTION_PACKED),
                (l.linear, vec![output], output.rows),
            ]
        });
        let AttentionLayer { dims, weights, .. } = layers[0];
        let top_blocks = dims.top_blocks();
        let held = Rows { device, rows };
        let sparse = (tokens > dims.dense_tokens()).then(|| {
            Ok::<_, ModelError>(SparseScratch {
                query: held.f32(weights.indexer_query.rows)?,
                key: held.f32(weights.indexer_key.rows)?,
                selection: SelectionScratch::new(device, tokens, rows, prompt_score_rows(tokens))?,
                // Each lane may leave a tile short; rows apart take one each.
                lists: BlockLists::new(
                    device,
                    top_blocks,
                    (rows / LANE_ROWS + lanes as u32).max(MAX_LANES as u32),
                )?,
            })
        });
        Ok(AttentionLayerScratch {
            rows,
            packed: held.bf16(ATTENTION_PACKED)?,
            hidden: held.bf16(weights.output.columns)?,
            attention: AttentionScratch::new(device, lanes, rows, tokens, top_blocks)?,
            linear: linear_scratch(device, projections, rows)?,
            sparse: sparse.transpose()?,
        })
    }

    /// The table that a step of `rows` rows reads its input from, if any.
    pub fn input_table<'s>(
        &self,
        rows: u32,
        scratch: &'s AttentionLayerScratch,
    ) -> Result<Option<InputTable<'s>>> {
        self.linear
            .input_table(&self.packed(), rows, &scratch.linear)
    }

    /// `output = mixer(input)` for the step's bf16 rows, after the step's
    /// [`KvStep::rope_tables`]. From three rows on both must hold whole lanes
    /// of [`LANE_ROWS`] rows. Once a lane is past the dense attention's
    /// tokens, the rows of all read the blocks they select.
    pub fn decode<'a>(
        &self,
        graph: &mut CommandGraph,
        step: &KvStep,
        input: impl Into<MixerInput<'a>>,
        output: &Buffer,
        scratch: &AttentionLayerScratch,
    ) -> Result<()> {
        let MixerInput {
            rows: input,
            tabulated,
        } = input.into();
        let rows = step.block.rows();
        over_scratch("an attention step", rows, scratch.rows)?;
        let selects = step.most_tokens() > self.dims.dense_tokens();
        let sparse = scratch.sparse.as_ref().filter(|_| selects);
        if let Some(sparse) = sparse {
            self.select(graph, step, input, sparse)?;
        } else {
            let raw_keys = step.layer_keys(&step.raw_keys, self.index)?;
            let key = &self.weights.indexer_key;
            float_projection(graph, key, input, Target::bf16(&raw_keys, key.rows), rows)?;
            if step.block.is_prompt() {
                indexer_prompt(graph, self.weights, self.index, step)?;
            } else {
                indexer_pool(graph, self.weights, self.index, step)?;
            }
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
            Input::tabulated_or(tabulated, input),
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
            self.dims.top_blocks(),
            step,
            packed,
            hidden,
            tabulated.then_some(linear),
            sparse.map(|s| (&s.lists, &s.selection)),
            attention,
        )?;
        let hidden = Input::tabulated_or(tabulated, hidden);
        self.linear.project(
            graph,
            &last,
            hidden,
            Target::bf16(output, self.weights.output.rows),
            rows,
            linear,
        )
    }

    /// Indexes a step's rows and lists the blocks they attend.
    fn select(
        &self,
        graph: &mut CommandGraph,
        step: &KvStep,
        input: &Buffer,
        sparse: &SparseScratch,
    ) -> Result<()> {
        let SparseScratch {
            query,
            key,
            selection,
            lists,
        } = sparse;
        let w = self.weights;
        for (weights, target) in [(&w.indexer_query, query), (&w.indexer_key, key)] {
            let target = Target::f32(target, weights.rows);
            float_projection(graph, weights, input, target, step.block.rows())?;
        }
        let top_blocks = self.dims.top_blocks();
        if step.block.is_prompt() {
            let query_norm = &w.indexer_query_norm;
            indexer_project(graph, query_norm, self.index, query, key, step, selection)?;
            indexer_prompt(graph, w, self.index, step)?;
            indexer_select(graph, self.index, top_blocks, step, selection)?;
        } else {
            indexer_project_pool(graph, w, self.index, query, key, step, selection)?;
            indexer_select_rows(graph, self.index, top_blocks, step, selection)?;
        }
        attention_block_lists(graph, step, selection, lists)
    }

    /// The projections side by side in a packed row.
    fn packed(&self) -> [&Planes; 3] {
        let w = self.weights;
        [&w.query_gate, &w.key, &w.value]
    }
}
