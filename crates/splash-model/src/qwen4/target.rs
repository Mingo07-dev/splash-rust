//! The family behind what the engine and a draft use of any.

use splash_gguf::GgufFile;
use splash_metal::{Buffer, CommandGraph, Device};

use super::dimensions::{DEFAULT_SAMPLING, STOP_TOKENS, inverse_frequencies};
use super::graph::{Checkpoint, Model, Scratch, States, Step};
use super::kv::MOST_TOKENS;
use super::vocabulary::narrower_heads;
use crate::draft::DraftHead;
use crate::ops::{DRAFT_ROWS, Tree};
use crate::planes::Planes;
use crate::sampling::Sampling;
use crate::selection::RowMode;
use crate::target::{
    DraftTarget, PictureRows, TargetModel, TargetScratch, TargetSizes, TargetStates,
};
use crate::{ModelError, Result};

/// Of M6 on an M1 Max after a few hundred tokens, for as many guesses as its
/// draft makes.
const CYCLE_COSTS: [f32; DRAFT_ROWS as usize] = [27.4, 30.7, 33.3, 35.0, 36.6, 38.1, 39.6, 41.3];

impl DraftTarget for Model<'_> {
    fn sizes(&self) -> TargetSizes {
        self.dims.sizes()
    }

    fn embed_tokens(
        &self,
        graph: &mut CommandGraph,
        device: &Device,
        tokens: &[u32],
        output: &Buffer,
    ) -> Result<()> {
        let rows = tokens.len() as u32;
        self.embed_tokens(graph, &device.buffer_with(tokens)?, output, rows);
        Ok(())
    }

    fn inverse_frequencies(&self, theta: f32, pairs: u32) -> Vec<f32> {
        inverse_frequencies(theta, pairs)
    }

    fn vocabulary_head(&self) -> &Planes {
        &self.head.output
    }

    fn narrower_heads(&self, device: &Device, file: &GgufFile) -> Result<Vec<DraftHead>> {
        narrower_heads(device, file, self)
    }
}

impl TargetModel for Model<'_> {
    type States = States;
    type Step = Step;
    type Scratch = Scratch;

    const STOP_TOKENS: &'static [u32] = &STOP_TOKENS;
    const DEFAULT_SAMPLING: Sampling = DEFAULT_SAMPLING;
    const MOST_TOKENS: u32 = MOST_TOKENS;
    /// Of about 71 MiB each with a draft's.
    const COPIES: usize = 8;
    const CYCLE_COSTS: &'static [f32] = &CYCLE_COSTS;

    fn mode(&self) -> RowMode {
        self.mode
    }

    /// Rows that share a tile round with their neighbours: a chain's.
    fn takes_trees(&self) -> bool {
        self.mode == RowMode::Independent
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
        pictures: &[PictureRows],
    ) -> Result<Step> {
        if !pictures.is_empty() {
            return Err(ModelError::Unsupported("a picture in Qwen4".into()));
        }
        self.prompt(device, states, lane, tokens)
    }

    fn decode_first(&self, graph: &mut CommandGraph, step: &Step, scratch: &Scratch) -> Result<()> {
        self.decode_first(graph, step, scratch)
    }

    fn decode_rest(&self, graph: &mut CommandGraph, step: &Step, scratch: &Scratch) -> Result<()> {
        self.decode_rest(graph, step, scratch)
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
