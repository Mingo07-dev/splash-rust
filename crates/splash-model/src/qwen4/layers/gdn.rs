//! The GDN mixer: one fused projection in, the recurrence, one projection out.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/GDN.cpp and the GDN part of its Qwen4 graph (Apache-2.0; see
//! NOTICE).

use splash_metal::{Buffer, CommandGraph, Device};

use super::MixerInput;
use crate::Result;
use crate::ops::{
    GdnPrefillScratch, Input, InputTable, LinearOps, LinearScratch, PACKED_STRIDE, Target,
    gdn_decode, gdn_prefill,
};
use crate::planes::Planes;
use crate::qwen4::state::{GdnPrefill, GdnStep};
use crate::qwen4::weights::GdnWeights;
use crate::scratch::{Rows, linear_scratch, over_scratch};

/// What the GDN layers of one command graph share.
#[derive(Clone, Debug)]
pub struct GdnScratch {
    rows: u32,
    /// Queries, keys, values, gate, beta and alpha of each row,
    /// [`PACKED_STRIDE`] apart.
    pub packed: Buffer,
    /// The rows the output projection takes.
    pub hidden: Buffer,
    prefill: GdnPrefillScratch,
    linear: LinearScratch,
}

/// The `index`-th of the GDN layers.
#[derive(Clone, Copy, Debug)]
pub struct GdnLayer<'a> {
    pub weights: &'a GdnWeights,
    pub index: u32,
    pub linear: LinearOps,
}

impl GdnLayer<'_> {
    /// Scratch for steps of up to `rows` rows of any of `layers`.
    pub fn scratch(layers: &[Self], device: &Device, rows: u32) -> Result<GdnScratch> {
        let projections = layers.iter().flat_map(|l| {
            let output = &l.weights.output;
            [
                (l.linear, l.packed().to_vec(), PACKED_STRIDE),
                (l.linear, vec![output], output.rows),
            ]
        });
        let output = &layers[0].weights.output;
        let held = Rows { device, rows };
        Ok(GdnScratch {
            rows,
            packed: held.bf16(PACKED_STRIDE)?,
            hidden: held.bf16(output.columns)?,
            prefill: GdnPrefillScratch::new(device, rows)?,
            linear: linear_scratch(device, projections, rows)?,
        })
    }

    /// The table that a decode step of `rows` rows reads its input from, if any.
    pub fn input_table<'s>(
        &self,
        rows: u32,
        scratch: &'s GdnScratch,
    ) -> Result<Option<InputTable<'s>>> {
        self.linear
            .input_table(&self.packed(), rows, &scratch.linear)
    }

    /// `output = mixer(input)` for the step's bf16 rows. From three rows on
    /// both must hold whole lanes of [`LANE_ROWS`] rows.
    pub fn decode<'a>(
        &self,
        graph: &mut CommandGraph,
        step: &GdnStep,
        input: impl Into<MixerInput<'a>>,
        output: &Buffer,
        scratch: &GdnScratch,
    ) -> Result<()> {
        let rows = step.block.rows();
        over_scratch("a GDN step", rows, scratch.rows)?;
        let GdnScratch {
            packed,
            hidden,
            linear,
            ..
        } = scratch;
        self.project_packed(graph, rows, input.into(), scratch)?;
        let last = [&self.weights.output];
        let tabulated = self.linear.takes_table(&last, rows)?;
        let table = tabulated.then_some(linear);
        gdn_decode(graph, self.weights, self.index, step, packed, hidden, table)?;
        let hidden = Input::tabulated_or(tabulated, hidden);
        self.project_output(graph, rows, hidden, output, scratch)
    }

    /// [`Self::decode`] for a prompt's rows.
    pub fn prefill<'a>(
        &self,
        graph: &mut CommandGraph,
        step: &GdnPrefill,
        input: impl Into<MixerInput<'a>>,
        output: &Buffer,
        scratch: &GdnScratch,
    ) -> Result<()> {
        let rows = step.rows;
        over_scratch("a GDN prompt", rows, scratch.rows)?;
        self.project_packed(graph, rows, input.into(), scratch)?;
        let GdnScratch {
            packed,
            hidden,
            prefill,
            ..
        } = scratch;
        gdn_prefill(
            graph,
            self.weights,
            self.index,
            step,
            packed,
            hidden,
            prefill,
        )?;
        self.project_output(graph, rows, Input::Rows(hidden), output, scratch)
    }

    fn project_packed(
        &self,
        graph: &mut CommandGraph,
        rows: u32,
        input: MixerInput<'_>,
        scratch: &GdnScratch,
    ) -> Result<()> {
        let target = Target::bf16(&scratch.packed, PACKED_STRIDE);
        let input = Input::tabulated_or(input.tabulated, input.rows);
        self.linear
            .project(graph, &self.packed(), input, target, rows, &scratch.linear)
    }

    fn project_output(
        &self,
        graph: &mut CommandGraph,
        rows: u32,
        hidden: Input<'_>,
        output: &Buffer,
        scratch: &GdnScratch,
    ) -> Result<()> {
        let weights = &self.weights.output;
        let target = Target::bf16(output, weights.rows);
        self.linear
            .project(graph, &[weights], hidden, target, rows, &scratch.linear)
    }

    /// The projections side by side in a packed row.
    fn packed(&self) -> [&Planes; 3] {
        let w = self.weights;
        [&w.qkv, &w.gate, &w.beta_alpha]
    }
}
