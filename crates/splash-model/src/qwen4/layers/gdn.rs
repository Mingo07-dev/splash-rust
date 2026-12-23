//! The GDN mixer: one fused projection in, the recurrence, one projection out.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/GDN.cpp and the GDN part of its Qwen4 graph (Apache-2.0; see
//! NOTICE).

use splash_metal::{Buffer, CommandGraph, Device};

use super::{Rows, linear_scratch, over_scratch};
use crate::Result;
use crate::ops::{Input, LinearOps, LinearScratch, PACKED_STRIDE, Target, gdn_decode};
use crate::qwen4::state::GdnStep;
use crate::qwen4::weights::{GdnWeights, Planes};

/// What the GDN layers of one command graph share.
#[derive(Clone, Debug)]
pub struct GdnScratch {
    rows: u32,
    /// Queries, keys, values, gate, beta and alpha of each row,
    /// [`PACKED_STRIDE`] apart.
    pub packed: Buffer,
    /// The rows the output projection takes.
    pub hidden: Buffer,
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
            linear: linear_scratch(device, projections, rows)?,
        })
    }

    /// `output = mixer(input)` for the step's bf16 rows. From three rows on
    /// both must hold whole lanes of [`LANE_ROWS`] rows.
    pub fn decode(
        &self,
        graph: &mut CommandGraph,
        step: &GdnStep,
        input: &Buffer,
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
        let input = Input::Rows(input);
        self.linear.project(
            graph,
            &self.packed(),
            input,
            Target::bf16(packed, PACKED_STRIDE),
            rows,
            linear,
        )?;

        let last = [&self.weights.output];
        let tabulated = self.linear.takes_table(&last, rows)?;
        let table = tabulated.then_some(linear);
        gdn_decode(graph, self.weights, self.index, step, packed, hidden, table)?;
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
        [&w.qkv, &w.gate, &w.beta_alpha]
    }
}
