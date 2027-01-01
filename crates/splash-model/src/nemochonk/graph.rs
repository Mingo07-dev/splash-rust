//! The whole model: tokens in, a row of logits for each out.
//!
//! Translated in part from iansltx/splash (bb82b06f),
//! runtime/model/NemoChonk.cpp (Apache-2.0; see NOTICE). Changes: a decode
//! step leaves the logits of all its rows; nothing goes to the ANE.

use splash_gguf::GgufFile;
use splash_metal::{Buffer, CommandGraph, Device, Storage};

use super::Dimensions;
use super::dimensions::LayerKind;
use super::kv::{KvState, KvStep};
use super::layer::{Layer, LayerScratch};
use super::state::{GdpState, GdpStep};
use super::weights::{EmbeddingWeights, HeadWeights, LayerWeights, MixerWeights, WeightLoader};
use crate::ops::{
    Block, Input, LinearOps, MAX_BLOCK_ROWS, RowsAt, Target, WideRead, WideRows, WideWrite,
    copy_rows,
};
use crate::scratch::Rows;
use crate::selection::RowMode;
use crate::target::PictureRows;
use crate::{ModelError, Result};

#[derive(Debug)]
pub struct Model<'a> {
    pub dims: Dimensions,
    pub layers: Vec<LayerWeights>,
    pub head: HeadWeights,
    /// Of the steps, their scratch and their graphs alike.
    pub mode: RowMode,
    /// Each layer's place among those of its mixer.
    mixer_places: Vec<usize>,
    /// The blocks before each layer, and before the head.
    block_places: Vec<u32>,
    pub(super) embedding: EmbeddingWeights<'a>,
    cores: u32,
}

/// What the one lane carries from step to step.
#[derive(Debug)]
pub struct States {
    pub gdp: GdpState,
    pub kv: KvState,
}

/// What the lane carries on after some tokens, but for its KV rows, which stay
/// where they are: about 31 MiB.
#[derive(Clone, Debug)]
pub struct Checkpoint {
    gdp: Vec<u8>,
    tokens: u32,
}

/// A decode step, or a part of a prompt.
#[derive(Clone, Debug)]
pub struct Step {
    pub block: Block,
    pub gdp: GdpStep,
    pub kv: KvStep,
    /// bf16.
    embedded: Buffer,
    /// What stands for some of a prompt's tokens.
    pub(super) pictures: Vec<PictureRows>,
}

impl Step {
    pub fn rows(&self) -> u32 {
        self.block.rows()
    }
}

/// What the layers of one command graph share, and the logits it leaves.
#[derive(Clone, Debug)]
pub struct Scratch {
    /// f32, a row of the vocabulary for each row of a decode step, or one for
    /// a prompt's last row.
    pub(super) logits: Buffer,
    pub(super) layers: LayerScratch,
}

impl States {
    /// An empty lane for up to `tokens` tokens.
    pub fn new(device: &Device, model: &Model<'_>, tokens: u32) -> Result<Self> {
        let mixers = model.layers.iter().map(|layer| &layer.mixer);
        let gdp = mixers.filter_map(|mixer| match mixer {
            MixerWeights::Gdp(weights) => Some(weights.clone()),
            MixerWeights::SparseAttention(_) => None,
        });
        Ok(Self {
            gdp: GdpState::new(device, &model.dims, gdp.collect())?,
            kv: KvState::new(device, &model.dims, tokens)?,
        })
    }

    pub fn reset(&mut self) -> Result<()> {
        self.kv.rewind(0);
        self.gdp.reset()
    }

    pub fn checkpoint(&self) -> Result<Checkpoint> {
        Ok(Checkpoint {
            gdp: self.gdp.current().read()?,
            tokens: self.kv.committed(),
        })
    }

    pub fn restore(&mut self, checkpoint: &Checkpoint) -> Result<()> {
        self.gdp.restore(&checkpoint.gdp)?;
        self.kv.rewind(checkpoint.tokens);
        Ok(())
    }

    /// Goes on from after the first `rows` rows of the last step, once `graph`
    /// has run: some of a decode step's, or all, or none.
    pub fn accept(&mut self, graph: &mut CommandGraph, rows: u32) -> Result<()> {
        self.gdp.accept(graph, rows)?;
        self.kv.accept(rows)
    }
}

impl<'a> Model<'a> {
    pub fn load(device: &Device, file: &'a GgufFile) -> Result<Self> {
        let dims = Dimensions::from_metadata(&file.header().metadata)?;
        let loader = WeightLoader::new(device, file, &dims);
        let kinds = dims.layer_kinds();
        let place = |at: usize| {
            let alike = |kind: &&LayerKind| kind.mixer == kinds[at].mixer;
            kinds[..at].iter().filter(alike).count()
        };
        Ok(Self {
            layers: (0..)
                .zip(&kinds)
                .map(|(layer, &kind)| loader.layer(layer, kind))
                .collect::<Result<_>>()?,
            head: loader.head()?,
            mode: RowMode::default(),
            mixer_places: (0..kinds.len()).map(place).collect(),
            block_places: dims.block_places(),
            embedding: EmbeddingWeights::open(file, &dims)?,
            cores: device.capabilities().gpu_cores,
            dims,
        })
    }

    /// Scratch for steps or prompts of up to `rows` rows of a sequence of up to
    /// `tokens` tokens.
    pub fn scratch(&self, device: &Device, rows: u32, tokens: u32) -> Result<Scratch> {
        let layers: Vec<_> = (0..self.layers.len()).map(|l| self.layer(l)).collect();
        let logits = Rows {
            device,
            rows: rows.min(MAX_BLOCK_ROWS),
        };
        Ok(Scratch {
            logits: logits.f32(self.dims.vocabulary)?,
            layers: LayerScratch::new(device, &layers, &self.head, rows, tokens)?,
        })
    }

    /// The step of the `tokens` after the lane's, which `block` is of. Until
    /// [`States::accept`], another one replaces it.
    pub fn step(
        &self,
        device: &Device,
        states: &mut States,
        tokens: &[u32],
        block: Block,
    ) -> Result<Step> {
        let rows = block.rows();
        if block.lanes().len() != 1 || tokens.len() != rows as usize {
            let step = format!("a step of {} lanes", block.lanes().len());
            return Err(ModelError::Unsupported(step));
        }
        let bytes = tokens.len() * self.dims.hidden as usize * size_of::<u16>();
        let embedded = device.buffer(bytes, Storage::Shared)?;
        self.embedding.write_rows(tokens, &embedded)?;
        Ok(Step {
            kv: states.kv.step(rows)?,
            gdp: states.gdp.step(rows),
            embedded,
            pictures: Vec::new(),
            block,
        })
    }

    /// Starts the streams with the step's embedded tokens and pictures, as the
    /// first layer takes them.
    pub fn embed(&self, graph: &mut CommandGraph, step: &Step, scratch: &Scratch) {
        for picture in &step.pictures {
            let at = |buffer, row| RowsAt {
                buffer,
                row,
                stride: self.dims.hidden,
                column: 0,
            };
            let (from, to) = (at(&picture.rows, 0), at(&step.embedded, picture.first));
            copy_rows(graph, from, to, picture.count, self.dims.hidden);
        }
        let (read, second) = self.layer(0).reads(&scratch.layers);
        let wide = scratch.layers.wide(&self.dims, step.rows());
        wide.start(graph, &step.embedded, read, second);
    }

    /// Runs a layer after the one before it. The last one leaves the head's
    /// input: of a prompt, its last row's in the first one's place.
    pub fn decode_layer(
        &self,
        graph: &mut CommandGraph,
        index: usize,
        step: &Step,
        scratch: &Scratch,
    ) -> Result<()> {
        let layers = &scratch.layers;
        let write = self.layer(index).decode(graph, step, layers)?;
        let wide = layers.wide(&self.dims, step.rows());
        if index + 1 < self.layers.len() {
            let (read, second) = self.layer(index + 1).reads(layers);
            wide.write_read(graph, write, read, second);
        } else {
            let read = WideRead {
                weights: &self.head.read,
                output: &layers.normalized,
            };
            if step.block.is_prompt() && !self.captures_head(layers) {
                self.read_last(graph, wide, write, read)?;
            } else {
                wide.write_read(graph, write, read, None);
                layers.capture(graph, self.blocks(), [step.rows(), self.dims.hidden]);
                if step.block.is_prompt() {
                    layers.last_first(graph, [step.rows(), self.dims.hidden]);
                }
            }
        }
        // All layers in one command buffer would pass the time macOS gives it.
        if step.block.is_prompt() {
            graph.cut();
        }
        Ok(())
    }

    /// The mixers and networks of all layers.
    pub(super) fn blocks(&self) -> u32 {
        self.block_places[self.layers.len()]
    }

    fn captures_head(&self, layers: &LayerScratch) -> bool {
        let captures = layers.captures.as_ref();
        captures.is_some_and(|captures| captures.takes(self.blocks()))
    }

    /// Writes and reads the last of the rows alone.
    fn read_last(
        &self,
        graph: &mut CommandGraph,
        wide: WideRows<'_>,
        write: WideWrite<'_>,
        read: WideRead<'_>,
    ) -> Result<()> {
        let hidden = self.dims.hidden as usize;
        let last = |buffer: &Buffer, bytes: usize| {
            let row = wide.rows as usize - 1;
            buffer.view(row * bytes, bytes)
        };
        let streams = self.dims.streams as usize * hidden * size_of::<f32>();
        let update = hidden * size_of::<u16>();
        let plus = write.plus.map(|plus| last(plus, update)).transpose()?;
        let write = WideWrite {
            weights: write.weights,
            update: &last(write.update, update)?,
            plus: plus.as_ref(),
        };
        let wide = WideRows {
            streams: &last(wide.streams, streams)?,
            rows: 1,
            ..wide
        };
        wide.write_read(graph, write, read, None);
        Ok(())
    }

    /// The logits after the last layer.
    pub fn decode_head(
        &self,
        graph: &mut CommandGraph,
        step: &Step,
        scratch: &Scratch,
    ) -> Result<()> {
        let LayerScratch {
            normalized, linear, ..
        } = &scratch.layers;
        let rows = match step.block.is_prompt() {
            true => 1,
            false => step.rows(),
        };
        let target = Target::f32(&scratch.logits, self.dims.vocabulary);
        let input = Input::Rows(normalized);
        self.linear()
            .project(graph, &[&self.head.output], input, target, rows, linear)
    }

    fn layer(&self, index: usize) -> Layer<'_> {
        Layer {
            dims: &self.dims,
            weights: &self.layers[index],
            index: self.mixer_places[index],
            block: self.block_places[index],
            linear: self.linear(),
        }
    }

    fn linear(&self) -> LinearOps {
        LinearOps {
            cores: self.cores,
            mode: self.mode,
        }
    }
}
