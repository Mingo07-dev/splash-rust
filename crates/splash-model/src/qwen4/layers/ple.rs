//! The n-gram embedding ahead of one layer: its gathered table rows, projected
//! to a key and a value, added to every residual stream.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/model/Qwen4ExpTarget.cpp (Apache-2.0; see NOTICE).

use splash_metal::{Buffer, CommandGraph, Device};

use crate::Result;
use crate::ops::{
    Input, LinearOps, LinearScratch, Target, embed_iq4_nl, ngram_convolution, ngram_gate,
};
use crate::qwen4::Dimensions;
use crate::qwen4::ple::PleStep;
use crate::qwen4::weights::PleWeights;
use crate::scratch::{Rows, linear_scratch, over_scratch};

#[derive(Clone, Debug)]
pub struct PleScratch {
    rows: u32,
    /// The table rows of all heads of a row side by side, bf16.
    pub gathered: Buffer,
    key: Buffer,
    value: Buffer,
    gated: Buffer,
    linear: LinearScratch,
}

#[derive(Clone, Copy, Debug)]
pub struct PleLayer<'a> {
    pub dims: &'a Dimensions,
    pub weights: &'a PleWeights,
    pub linear: LinearOps,
}

impl PleLayer<'_> {
    /// Scratch for steps of up to `rows` rows.
    pub fn scratch(&self, device: &Device, rows: u32) -> Result<PleScratch> {
        let PleWeights { key, value, .. } = self.weights;
        let projections = [key, value].map(|p| (self.linear, vec![p], p.rows));
        let held = Rows { device, rows };
        Ok(PleScratch {
            rows,
            gathered: held.bf16(self.dims.ple_width())?,
            key: held.bf16(key.rows)?,
            value: held.bf16(value.rows)?,
            gated: held.f32(self.dims.stream_width())?,
            linear: linear_scratch(device, projections.into_iter(), rows)?,
        })
    }

    /// Adds the embedding of the step's rows to `streams`, which hold every
    /// branch before it.
    pub fn decode(
        &self,
        graph: &mut CommandGraph,
        step: &PleStep,
        streams: &Buffer,
        scratch: &PleScratch,
    ) -> Result<()> {
        let rows = step.block.rows();
        over_scratch("an n-gram step", rows, scratch.rows)?;
        let PleScratch {
            gathered,
            key,
            value,
            gated,
            linear,
            ..
        } = scratch;
        let head = self.dims.ple_head;
        let heads = rows * self.dims.ple_width() / head;
        embed_iq4_nl(
            graph,
            &step.slots,
            &step.table_rows,
            gathered,
            heads,
            heads,
            head,
        );
        for (planes, buffer) in [(&self.weights.key, key), (&self.weights.value, value)] {
            let target = Target::bf16(buffer, planes.rows);
            let input = Input::Rows(gathered);
            self.linear
                .project(graph, &[planes], input, target, rows, linear)?;
        }
        ngram_gate(
            graph,
            self.dims,
            self.weights,
            step,
            key,
            value,
            streams,
            gated,
        );
        ngram_convolution(graph, self.dims, self.weights, step, gated, streams);
        Ok(())
    }
}
