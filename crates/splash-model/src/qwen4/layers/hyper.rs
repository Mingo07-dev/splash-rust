//! The mix ahead of each branch: the residual streams normalized, gated
//! through a low rank and averaged into the branch's input.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/model/Qwen4ExpTarget.cpp (Apache-2.0; see NOTICE). Changes: the
//! low rank's activation and the mix are folded into the table of the next
//! projection where that reads one, never into the projection before them.

use splash_metal::{Buffer, CommandGraph, Device};

use crate::Result;
use crate::ops::{
    FusedScratch, HyperMix, HyperOps, HyperScratch, Input, InputTable, LinearOps, LinearScratch,
    Target,
};
use crate::planes::Planes;
use crate::qwen4::weights::HyperWeights;
use crate::scratch::{Rows, linear_scratch, over_scratch};
use crate::selection::RowMode;

/// What the mixes of one command graph share.
#[derive(Clone, Debug)]
pub struct MixScratch {
    rows: u32,
    normalized: Buffer,
    low: Buffer,
    gate: Buffer,
    hyper: HyperScratch,
    fused: FusedScratch,
    linear: LinearScratch,
}

/// The residual streams and what is still to be added to them.
#[derive(Clone, Debug)]
pub struct Residual {
    /// f32, all streams of a row side by side.
    pub streams: Buffer,
    /// The f32 weight of the last mix's branch for each row and stream.
    pub weights: Buffer,
    /// The last branch's bf16 rows.
    pub branch: Buffer,
}

#[derive(Clone, Copy, Debug)]
pub struct MixLayer<'a> {
    pub weights: &'a HyperWeights,
    pub hyper: HyperOps,
    pub linear: LinearOps,
}

impl<'l> MixLayer<'l> {
    /// Scratch for steps of up to `rows` rows of any of `layers`.
    pub fn scratch(layers: &[Self], device: &Device, rows: u32) -> Result<MixScratch> {
        let first = layers[0].weights;
        let projections = layers.iter().flat_map(|l| {
            let of = |planes: &'l Planes| (l.linear, vec![planes], planes.rows);
            [of(&l.weights.down), of(&l.weights.up)]
        });
        let held = Rows { device, rows };
        Ok(MixScratch {
            rows,
            normalized: held.bf16(first.down.columns)?,
            low: held.bf16(first.down.rows)?,
            gate: held.bf16(first.up.rows)?,
            hyper: HyperScratch::new(device, rows)?,
            fused: FusedScratch::new(device, rows)?,
            linear: linear_scratch(device, projections, rows)?,
        })
    }

    /// `output = mix(streams)` for `rows` rows, bf16. A mix with an injection
    /// leaves its branch's weights. `combines`: the last branch is still to be
    /// added to the streams, which is done first. `table`: of the projection
    /// that reads `output` first, where that takes one, which is filled too.
    #[allow(clippy::too_many_arguments)]
    pub fn decode(
        &self,
        graph: &mut CommandGraph,
        rows: u32,
        residual: &Residual,
        combines: bool,
        output: &Buffer,
        table: Option<InputTable<'_>>,
        scratch: &MixScratch,
    ) -> Result<()> {
        over_scratch("a mix", rows, scratch.rows)?;
        let inject = self.weights.inject.as_ref().map(|f| &f.buffer);
        let mix = HyperMix {
            streams: &residual.streams,
            norm: &self.weights.norm.buffer,
            normalized: &scratch.normalized,
            inject,
            weights: (combines || inject.is_some()).then_some(&residual.weights),
            branch: combines.then_some(&residual.branch),
        };
        if self.linear.mode == RowMode::Independent && HyperOps::fuses(self.weights, rows) {
            let scratch = (&scratch.hyper, &scratch.fused);
            return self
                .hyper
                .fused(graph, self.weights, &mix, output, table, scratch, rows);
        }
        self.hyper.normalize(graph, &mix, &scratch.hyper, rows)?;
        let HyperWeights { down, up, .. } = self.weights;
        let linear = &scratch.linear;
        let normalized = Input::Rows(&scratch.normalized);
        let low = Target::bf16(&scratch.low, down.rows);
        self.linear
            .project(graph, &[down], normalized, low, rows, linear)?;
        let tabulated = self.linear.takes_table(&[up], rows)?;
        self.hyper
            .low(graph, &scratch.low, tabulated.then_some(linear), rows);
        let low = Input::tabulated_or(tabulated, &scratch.low);
        let gate = Target::bf16(&scratch.gate, up.rows);
        self.linear.project(graph, &[up], low, gate, rows, linear)?;
        self.hyper.mix(
            graph,
            &scratch.normalized,
            &scratch.gate,
            output,
            table.map(|t| t.scratch()),
            rows,
        );
        Ok(())
    }
}
