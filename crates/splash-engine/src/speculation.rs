//! Guessing the next tokens of one sequence with a draft.

use splash_metal::{CommandGraph, Device};
use splash_model::draft::{Draft, DraftContext, DraftScratch, greedy_chain};
use splash_model::ops::DRAFT_WINDOW;
use splash_model::qwen4::dimensions::STOP_TOKENS;
use splash_model::qwen4::graph::{Model, Scratch, Step};
use splash_model::{ModelError, Result};

/// A draft and what it has read of a sequence.
pub(crate) struct Speculation<'a> {
    draft: &'a Draft,
    context: DraftContext,
    scratch: DraftScratch,
}

impl<'a> Speculation<'a> {
    /// Nothing read yet, for steps of up to `rows` rows of `model`.
    pub(crate) fn new(
        device: &Device,
        model: &Model<'_>,
        draft: &'a Draft,
        rows: u32,
    ) -> Result<Self> {
        Ok(Self {
            draft,
            context: draft.context(device)?,
            scratch: draft.scratch(device, model, rows)?,
        })
    }

    /// Whether the guesses after a prompt read its rows before the last `left`.
    pub(crate) fn reads_back(left: usize) -> bool {
        left < DRAFT_WINDOW as usize
    }

    /// Reads the first `rows` rows of `step`, which `scratch` captured.
    pub(crate) fn follow(
        &mut self,
        graph: &mut CommandGraph,
        device: &Device,
        scratch: &Scratch,
        step: &Step,
        rows: u32,
    ) -> Result<()> {
        let captures = scratch.captures();
        let captures = captures.ok_or(ModelError::Unsupported("a draft without rows".into()))?;
        let start = step.kv.lanes[0].committed;
        let (context, captured) = (&mut self.context, &captures.rows);
        self.draft
            .follow(graph, device, context, captured, start, rows, &self.scratch)
    }

    /// The tokens likely to come after `anchor`, itself after all that was
    /// read. Runs `graph` with what they take.
    pub(crate) fn guess(
        &self,
        mut graph: CommandGraph,
        device: &Device,
        model: &Model<'_>,
        anchor: u32,
    ) -> Result<Vec<u32>> {
        let (context, scratch) = (&self.context, &self.scratch);
        self.draft
            .propose(&mut graph, device, model, context, anchor, scratch)?;
        device.run(&graph)?;
        Ok(greedy_chain(&self.draft.lattice(scratch)?, &STOP_TOKENS))
    }
}
