//! The family behind what the engine and a draft use of any.

use splash_metal::{Buffer, CommandGraph, Device};

use super::dimensions::{DEFAULT_SAMPLING, STOP_TOKENS, inverse_frequencies};
use super::graph::{Captures, Model, Scratch, Step};
use super::kv::{KvCheckpoint, KvStates, MOST_TOKENS};
use crate::ops::{Block, DRAFT_ROWS, Tree};
use crate::planes::Planes;
use crate::sampling::Sampling;
use crate::scratch::Rows;
use crate::selection::RowMode;
use crate::target::{
    DraftTarget, PictureRows, TargetModel, TargetScratch, TargetSizes, TargetStates, check_tokens,
    step_block,
};
use crate::{ModelError, Result};

/// Of the 30B in Q4_K on an M1 Max after 300 tokens, for as many guesses as its
/// draft makes.
const CYCLE_COSTS: [f32; DRAFT_ROWS as usize] = [97.5, 98.2, 98.6, 98.9, 99.8, 100.4, 102.6, 102.5];

/// Layers of a step the GPU starts on while the others are put together.
const FIRST_LAYERS: usize = 2;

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
        self.embed_tokens(graph, device, tokens, output)
    }

    fn inverse_frequencies(&self, theta: f32, pairs: u32) -> Vec<f32> {
        inverse_frequencies(theta, pairs)
    }

    fn vocabulary_head(&self) -> &Planes {
        &self.head.output
    }
}

impl TargetModel for Model<'_> {
    type States = KvStates;
    type Step = Step;
    type Scratch = Scratch;

    const STOP_TOKENS: &'static [u32] = &STOP_TOKENS;
    const DEFAULT_SAMPLING: Sampling = DEFAULT_SAMPLING;
    const MOST_TOKENS: u32 = MOST_TOKENS;
    /// Of about 118 MiB each with a draft's.
    const COPIES: usize = 4;
    const CYCLE_COSTS: &'static [f32] = &CYCLE_COSTS;

    fn mode(&self) -> RowMode {
        self.mode
    }

    fn takes_trees(&self) -> bool {
        false
    }

    fn states(&self, device: &Device, lanes: usize, tokens: u32) -> Result<KvStates> {
        self.states(device, lanes, tokens)
    }

    fn scratch(&self, device: &Device, lanes: usize, rows: u32, tokens: u32) -> Result<Scratch> {
        self.scratch(device, lanes, rows, tokens)
    }

    fn capturing(
        &self,
        device: &Device,
        mut scratch: Scratch,
        layers: &[u32],
        rows: u32,
    ) -> Result<Scratch> {
        if let Some(unknown) = layers.iter().find(|&&l| l >= self.dims.layers) {
            let what = format!("the output of layer {unknown}");
            return Err(ModelError::Unsupported(what));
        }
        let width = layers.len() as u32 * self.dims.hidden;
        scratch.captures = Some(Captures {
            rows: Rows { device, rows }.bf16(width)?,
            layers: layers.to_vec(),
        });
        Ok(scratch)
    }

    fn step_trees(
        &self,
        device: &Device,
        states: &mut KvStates,
        lanes: &[usize],
        tokens: &[&[u32]],
        trees: &[Tree],
    ) -> Result<Step> {
        let block = step_block(device, self, tokens, trees)?;
        let tokens = tokens.concat();
        check_tokens(&tokens, self.dims.vocabulary)?;
        Ok(Step {
            kv: states.step(device, lanes, block.clone())?,
            tokens: self.embedding.rows(device, &tokens)?,
            pictures: Vec::new(),
            block,
        })
    }

    fn prompt(
        &self,
        device: &Device,
        states: &mut KvStates,
        lane: usize,
        tokens: &[u32],
        pictures: &[PictureRows],
    ) -> Result<Step> {
        check_tokens(tokens, self.dims.vocabulary)?;
        let block = Block::prompt(device, tokens.len() as u32)?;
        check_pictures(pictures, self.dims.hidden, block.rows())?;
        Ok(Step {
            kv: states.prefill(device, lane, block.clone())?,
            tokens: self.embedding.rows(device, tokens)?,
            pictures: pictures.to_vec(),
            block,
        })
    }

    fn decode_first(&self, graph: &mut CommandGraph, step: &Step, scratch: &Scratch) -> Result<()> {
        self.embed(graph, step, scratch)?;
        (0..FIRST_LAYERS).try_for_each(|index| self.decode_layer(graph, index, step, scratch))
    }

    fn decode_rest(&self, graph: &mut CommandGraph, step: &Step, scratch: &Scratch) -> Result<()> {
        for index in FIRST_LAYERS..self.layers.len() {
            self.decode_layer(graph, index, step, scratch)?;
        }
        self.decode_head(graph, step, scratch)
    }
}

/// Refuses pictures' rows of another width than `hidden`, or past the
/// `step_rows`.
fn check_pictures(pictures: &[PictureRows], hidden: u32, step_rows: u32) -> Result<()> {
    let fits = |PictureRows { first, count, rows }: &&PictureRows| {
        let bytes = *count as usize * hidden as usize * size_of::<u16>();
        rows.len() == bytes && u64::from(*first) + u64::from(*count) <= u64::from(step_rows)
    };
    match pictures.iter().find(|picture| !fits(picture)) {
        Some(PictureRows { first, count, rows }) => Err(ModelError::Unsupported(format!(
            "{count} picture rows in {} bytes from row {first} of a step of {step_rows}",
            rows.len()
        ))),
        None => Ok(()),
    }
}

impl TargetStates for KvStates {
    type Step = Step;
    type Checkpoint = KvCheckpoint;

    fn committed(&self, lane: usize) -> u32 {
        self.committed(lane)
    }

    fn reset(&mut self) -> Result<()> {
        self.reset();
        Ok(())
    }

    fn checkpoint(&self, lane: usize) -> Result<KvCheckpoint> {
        self.checkpoint(lane)
    }

    fn restore(&mut self, lane: usize, checkpoint: &KvCheckpoint) -> Result<()> {
        self.restore(lane, checkpoint)
    }

    fn takes_prompt(&self, lane: usize) -> bool {
        self.takes_prefill(lane)
    }

    fn keep_prompt(&mut self, step: &Step) {
        self.keep_prefill(&step.kv);
    }

    fn accept(
        &mut self,
        device: &Device,
        graph: &mut CommandGraph,
        step: &Step,
        paths: &[u32],
    ) -> Result<()> {
        self.accept(device, graph, &step.kv, paths)
    }
}

impl TargetScratch for Scratch {
    fn logits(&self) -> &Buffer {
        &self.logits
    }

    fn captured(&self) -> Option<&Buffer> {
        self.captures.as_ref().map(|captures| &captures.rows)
    }
}
