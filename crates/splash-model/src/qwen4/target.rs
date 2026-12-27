//! The family behind what the engine and a draft use of any.

use splash_metal::{Buffer, CommandGraph, Device};

use super::dimensions::{DEFAULT_SAMPLING, STOP_TOKENS};
use super::graph::{Checkpoint, Model, Scratch, States, Step};
use super::kv::MOST_TOKENS;
use crate::Result;
use crate::ops::{DRAFT_ROWS, Tree};
use crate::sampling::Sampling;
use crate::selection::RowMode;
use crate::target::{TargetModel, TargetScratch, TargetSizes, TargetStates};

/// Of M6 on an M1 Max after a few hundred tokens, for as many guesses as its
/// draft makes.
const CYCLE_COSTS: [f32; DRAFT_ROWS as usize] = [27.4, 30.7, 33.3, 35.0, 36.6, 38.1, 39.6, 41.3];

impl TargetModel for Model<'_> {
    type States = States;
    type Step = Step;
    type Scratch = Scratch;

    const STOP_TOKENS: &'static [u32] = &STOP_TOKENS;
    const DEFAULT_SAMPLING: Sampling = DEFAULT_SAMPLING;
    const MOST_TOKENS: u32 = MOST_TOKENS;
    const CYCLE_COSTS: &'static [f32] = &CYCLE_COSTS;

    fn sizes(&self) -> TargetSizes {
        self.dims.sizes()
    }

    fn mode(&self) -> RowMode {
        self.mode
    }

    fn states(&self, device: &Device, lanes: usize, tokens: u32) -> Result<States> {
        States::new(device, &self.dims, lanes, tokens)
    }

    fn scratch(&self, device: &Device, lanes: usize, rows: u32, tokens: u32) -> Result<Scratch> {
        self.scratch(device, lanes, rows, tokens)
    }

    fn capturing(
        &self,
        device: &Device,
        scratch: Scratch,
        layers: &[u32],
        rows: u32,
    ) -> Result<Scratch> {
        self.capturing(device, scratch, layers, rows)
    }

    fn step_trees(
        &self,
        device: &Device,
        states: &mut States,
        lanes: &[usize],
        tokens: &[&[u32]],
        trees: &[Tree],
    ) -> Result<Step> {
        self.step_trees(device, states, lanes, tokens, trees)
    }

    fn prompt(
        &self,
        device: &Device,
        states: &mut States,
        lane: usize,
        tokens: &[u32],
    ) -> Result<Step> {
        self.prompt(device, states, lane, tokens)
    }

    fn decode_first(&self, graph: &mut CommandGraph, step: &Step, scratch: &Scratch) -> Result<()> {
        self.decode_first(graph, step, scratch)
    }

    fn decode_rest(&self, graph: &mut CommandGraph, step: &Step, scratch: &Scratch) -> Result<()> {
        self.decode_rest(graph, step, scratch)
    }

    fn embed_tokens(&self, graph: &mut CommandGraph, tokens: &Buffer, output: &Buffer, rows: u32) {
        self.embed_tokens(graph, tokens, output, rows);
    }
}

impl TargetStates for States {
    type Step = Step;
    type Checkpoint = Checkpoint;

    fn committed(&self, lane: usize) -> u32 {
        self.kv.committed(lane)
    }

    fn reset(&mut self) -> Result<()> {
        self.reset()
    }

    fn checkpoint(&self, lane: usize) -> Result<Checkpoint> {
        self.checkpoint(lane)
    }

    fn restore(&mut self, lane: usize, checkpoint: &Checkpoint) -> Result<()> {
        self.restore(lane, checkpoint)
    }

    fn takes_prompt(&self, lane: usize) -> bool {
        self.takes_prompt(lane)
    }

    fn keep_prompt(&mut self, step: &Step) {
        self.keep_prompt(step);
    }

    fn accept(
        &mut self,
        device: &Device,
        graph: &mut CommandGraph,
        step: &Step,
        paths: &[u32],
    ) -> Result<()> {
        self.accept(device, graph, step, paths)
    }
}

impl TargetScratch for Scratch {
    fn logits(&self) -> &Buffer {
        &self.logits
    }

    fn captured(&self) -> Option<&Buffer> {
        self.captures().map(|captures| &captures.rows)
    }
}
