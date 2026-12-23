//! The GDN mixer: one fused projection in, the recurrence, one projection out.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/GDN.cpp and the GDN part of its Qwen4 graph (Apache-2.0; see
//! NOTICE).

use splash_gguf::TensorType;
use splash_metal::{Buffer, CommandGraph, Device, Storage};

use crate::ops::{Input, LinearOps, LinearScratch, PACKED_STRIDE, ScratchSize, Target, gdn_decode};
use crate::qwen4::state::GdnStep;
use crate::qwen4::weights::{GdnWeights, Planes};
use crate::selection::LANE_ROWS;
use crate::{ModelError, Result};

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
    /// Scratch for steps of up to `rows` rows of any layer shaped like this
    /// one.
    pub fn scratch(&self, device: &Device, rows: u32) -> Result<GdnScratch> {
        let mut linear = ScratchSize::default();
        for rows in 1..=rows {
            for (segments, columns) in [
                (&self.packed()[..], PACKED_STRIDE),
                (&[&self.weights.output], self.weights.output.rows),
            ] {
                linear = linear.max(self.linear.scratch_size(segments, columns, rows)?);
            }
        }
        let held = rows.next_multiple_of(LANE_ROWS) as usize;
        // Shared, so that tests can read them.
        let bf16 = |columns: u32| device.buffer(held * columns as usize * 2, Storage::Shared);
        Ok(GdnScratch {
            rows,
            packed: bf16(PACKED_STRIDE)?,
            hidden: bf16(self.weights.output.columns)?,
            linear: LinearScratch::new(device, linear)?,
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
        if rows > scratch.rows {
            return Err(ModelError::Unsupported(
                "a GDN step over its scratch".into(),
            ));
        }
        let bf16 = |buffer, columns| Target {
            buffer,
            dtype: TensorType::BF16,
            columns,
        };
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
            bf16(packed, PACKED_STRIDE),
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
            bf16(output, self.weights.output.rows),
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
