//! The family behind what the engine uses of any.

use splash_gguf::GgufFile;
use splash_metal::{Buffer, CommandGraph, Device, Storage};

use super::dimensions::{DEFAULT_SAMPLING, STOP_TOKENS};
use super::graph::{Checkpoint, Model, Scratch, States, Step};
use super::kv::MOST_TOKENS;
use super::layer::Captures;
use super::vocabulary::narrower_heads;
use crate::draft::DraftHead;
use crate::ops::{Block, DRAFT_ROWS, RowsAt, Tree, copy_rows, path_rows};
use crate::planes::Planes;
use crate::sampling::Sampling;
use crate::scratch::Rows;
use crate::selection::RowMode;
use crate::target::{
    DraftTarget, PictureRows, TargetModel, TargetScratch, TargetSizes, TargetStates,
    check_pictures, check_tokens, step_block,
};
use crate::{ModelError, Result};

/// As `nemo_profile` waits for them after 300 tokens: a step and the draft's pass.
const CYCLE_COSTS: [f32; DRAFT_ROWS as usize] = [36.3, 39.5, 43.9, 47.8, 51.3, 54.8, 56.9, 59.5];

/// Layers of a step the GPU starts on while the others are put together.
const FIRST_LAYERS: usize = 2;

fn unsupported<T>(what: &str) -> Result<T> {
    Err(ModelError::Unsupported(format!("{what} of NemoChonk")))
}

fn check_lane(lane: usize) -> Result<()> {
    if lane > 0 {
        return unsupported("more than one lane");
    }
    Ok(())
}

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
        let width = self.dims.hidden;
        let bytes = tokens.len() * width as usize * size_of::<u16>();
        let embedded = device.buffer(bytes, Storage::Shared)?;
        self.embedding.write_rows(tokens, &embedded)?;
        let [source, destination] = [&embedded, output].map(|buffer| RowsAt {
            buffer,
            row: 0,
            stride: width,
            column: 0,
        });
        copy_rows(graph, source, destination, tokens.len() as u32, width);
        Ok(())
    }

    fn inverse_frequencies(&self, theta: f32, pairs: u32) -> Vec<f32> {
        crate::glimmer::dimensions::inverse_frequencies(theta, pairs)
    }

    fn vocabulary_head(&self) -> &Planes {
        &self.head.output
    }

    fn narrower_heads(&self, device: &Device, file: &GgufFile) -> Result<Vec<DraftHead>> {
        narrower_heads(device, file, &self.head.output)
    }
}

impl TargetModel for Model<'_> {
    type States = States;
    type Step = Step;
    type Scratch = Scratch;

    const STOP_TOKENS: &'static [u32] = &STOP_TOKENS;
    const DEFAULT_SAMPLING: Sampling = DEFAULT_SAMPLING;
    const MOST_TOKENS: u32 = MOST_TOKENS;
    /// Of about 31 MiB each.
    const COPIES: usize = 8;
    /// `[THINK][/THINK]`: the template keeps only a reasoning that has a text.
    const OPENING: usize = 2;
    const CYCLE_COSTS: &'static [f32] = &CYCLE_COSTS;

    fn mode(&self) -> RowMode {
        self.mode
    }

    fn takes_trees(&self) -> bool {
        false
    }

    fn states(&self, device: &Device, lanes: usize, tokens: u32) -> Result<States> {
        check_lane(lanes - 1)?;
        States::new(device, self, tokens)
    }

    fn scratch(&self, device: &Device, lanes: usize, rows: u32, tokens: u32) -> Result<Scratch> {
        check_lane(lanes - 1)?;
        self.scratch(device, rows, tokens)
    }

    /// The `blocks` are those of [`Captures`], and what is kept is what they
    /// read.
    fn capturing(
        &self,
        device: &Device,
        mut scratch: Scratch,
        blocks: &[u32],
        rows: u32,
    ) -> Result<Scratch> {
        if let Some(unknown) = blocks.iter().find(|&&block| block > self.blocks()) {
            return unsupported(&format!("block {unknown}"));
        }
        let width = blocks.len() as u32 * self.dims.hidden;
        scratch.layers.captures = Some(Captures {
            rows: Rows { device, rows }.bf16(width)?,
            blocks: blocks.to_vec(),
        });
        Ok(scratch)
    }

    fn step_trees(
        &self,
        device: &Device,
        states: &mut States,
        lanes: &[usize],
        tokens: &[&[u32]],
        trees: &[Tree],
    ) -> Result<Step> {
        lanes.iter().try_for_each(|&lane| check_lane(lane))?;
        let block = step_block(device, self, tokens, trees)?;
        let tokens = tokens.concat();
        check_tokens(&tokens, self.dims.vocabulary)?;
        self.step(device, states, &tokens, block)
    }

    fn prompt(
        &self,
        device: &Device,
        states: &mut States,
        lane: usize,
        tokens: &[u32],
        pictures: &[PictureRows],
    ) -> Result<Step> {
        check_lane(lane)?;
        check_tokens(tokens, self.dims.vocabulary)?;
        let block = Block::prompt(device, tokens.len() as u32)?;
        check_pictures(pictures, self.dims.hidden, block.rows())?;
        let mut step = self.step(device, states, tokens, block)?;
        step.pictures = pictures.to_vec();
        Ok(step)
    }

    fn decode_first(&self, graph: &mut CommandGraph, step: &Step, scratch: &Scratch) -> Result<()> {
        self.embed(graph, step, scratch);
        (0..FIRST_LAYERS).try_for_each(|index| self.decode_layer(graph, index, step, scratch))
    }

    fn decode_rest(&self, graph: &mut CommandGraph, step: &Step, scratch: &Scratch) -> Result<()> {
        for index in FIRST_LAYERS..self.layers.len() {
            self.decode_layer(graph, index, step, scratch)?;
        }
        self.decode_head(graph, step, scratch)
    }
}

impl TargetStates for States {
    type Step = Step;
    type Checkpoint = Checkpoint;

    fn committed(&self, _lane: usize) -> u32 {
        self.kv.committed()
    }

    fn reset(&mut self) -> Result<()> {
        self.reset()
    }

    fn checkpoint(&self, lane: usize) -> Result<Checkpoint> {
        check_lane(lane)?;
        self.checkpoint()
    }

    fn restore(&mut self, lane: usize, checkpoint: &Checkpoint) -> Result<()> {
        check_lane(lane)?;
        self.restore(checkpoint)
    }

    /// Always: a decode step leaves what a prompt does.
    fn takes_prompt(&self, _lane: usize) -> bool {
        true
    }

    fn keep_prompt(&mut self, step: &Step) {
        self.accept(&mut CommandGraph::new(), step.rows())
            .expect("the last step's rows are all accepted");
    }

    fn accept(
        &mut self,
        _device: &Device,
        graph: &mut CommandGraph,
        _step: &Step,
        paths: &[u32],
    ) -> Result<()> {
        let [path] = paths else {
            return unsupported("more than one lane");
        };
        self.accept(graph, path_rows(*path).count() as u32)
    }
}

impl TargetScratch for Scratch {
    fn logits(&self) -> &Buffer {
        &self.logits
    }

    fn captured(&self) -> Option<&Buffer> {
        let captures = self.layers.captures.as_ref();
        captures.map(|captures| &captures.rows)
    }
}
