//! The mixture of experts after each mixer: eight experts of 256 a row by the
//! router's scores, and a shared one behind a sigmoid gate.

use splash_metal::{Buffer, CommandGraph};

use crate::Result;
use crate::ops::{MoePlan, MoeScratch, moe_combine, moe_experts, moe_route};
use crate::qwen4::Dimensions;
use crate::qwen4::weights::MoeWeights;
use crate::selection::RowMode;

#[derive(Clone, Copy, Debug)]
pub struct MoeLayer<'a> {
    pub dims: &'a Dimensions,
    pub weights: &'a MoeWeights,
    pub mode: RowMode,
}

impl MoeLayer<'_> {
    /// `output = moe(input)` for `rows` bf16 rows.
    pub fn decode(
        &self,
        graph: &mut CommandGraph,
        rows: u32,
        input: &Buffer,
        output: &Buffer,
        scratch: &MoeScratch,
    ) -> Result<()> {
        let plan = MoePlan::new(self.dims, rows, self.mode);
        moe_route(graph, &plan, self.weights, input, scratch)?;
        moe_experts(graph, &plan, self.weights, input, scratch)?;
        moe_combine(graph, &plan, output, scratch)
    }
}
