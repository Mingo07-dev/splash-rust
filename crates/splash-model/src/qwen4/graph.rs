//! The whole model: tokens in, a row of logits for each out.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/model/Qwen4ExpTarget.cpp (Apache-2.0; see NOTICE). Changes: a
//! prompt goes a lane at a time; the submission splits the graph.

use splash_gguf::GgufFile;
use splash_metal::{Buffer, CommandGraph, Device};

use super::Dimensions;
use super::kv::{KvCheckpoint, KvStates, KvStep};
use super::layers::{
    AttentionLayer, AttentionLayerScratch, GdnLayer, GdnScratch, MixLayer, MixScratch, MixerInput,
    MoeLayer, PleLayer, PleScratch, Residual, Rows, linear_scratch,
};
use super::ple::{PleCheckpoint, PleStates, PleStep, PleTable};
use super::state::{GdnPrefill, GdnStates, GdnStep};
use super::weights::{HeadWeights, HyperWeights, LayerWeights, MixerWeights, WeightLoader};
use crate::ops::{
    Block, HyperOps, Input, InputTable, LinearOps, LinearScratch, MAX_BLOCK_ROWS, MoeScratch,
    RowsAt, Target, Tree, copy_rows, embed_iq4_nl,
};
use crate::selection::RowMode;
use crate::{ModelError, Result};

/// Layers of a step the GPU starts on while the others are put together, about
/// 3 ms of its time: with 1 or 4 as many tokens a second within noise.
const FIRST_LAYERS: usize = 2;

/// A model's weights, but for the n-gram table: that stays in the GGUF.
#[derive(Debug)]
pub struct Model<'a> {
    pub dims: Dimensions,
    pub layers: Vec<LayerWeights>,
    pub head: HeadWeights,
    /// Of the steps, their scratch and their graphs alike.
    pub mode: RowMode,
    embedding: Buffer,
    table: PleTable<'a>,
    cores: u32,
}

/// What the lanes of a model carry from step to step.
#[derive(Debug)]
pub struct States {
    pub gdn: GdnStates,
    pub kv: KvStates,
    pub ple: PleStates,
}

/// What a lane carries on after some tokens, but for their KV rows, which stay
/// where they are: about 61 MiB.
#[derive(Clone, Debug)]
pub struct Checkpoint {
    gdn: Vec<u8>,
    kv: KvCheckpoint,
    ple: PleCheckpoint,
}

/// The GDN layers' part of a step.
#[derive(Clone, Debug)]
pub enum GdnRows {
    Decode(GdnStep),
    Prompt(GdnPrefill),
}

/// A decode step of some lanes, or a part of one's prompt.
#[derive(Clone, Debug)]
pub struct Step {
    pub block: Block,
    pub gdn: GdnRows,
    pub kv: KvStep,
    pub ple: PleStep,
    /// Whether it leaves its rows in the scratch's captures, if it has them.
    pub captured: bool,
    tokens: Buffer,
}

/// The inputs of some layers' mixers, kept for a draft.
#[derive(Clone, Debug)]
pub struct Captures {
    /// bf16, for each row of a step the layers' one after the other.
    pub rows: Buffer,
    /// The layers whose outputs these are: the next one's mixer reads them.
    layers: Vec<u32>,
}

/// What the layers of one command graph share, and the logits it leaves.
#[derive(Clone, Debug)]
pub struct Scratch {
    pub residual: Residual,
    /// f32, a row of the vocabulary for each row of a decode step, or one for
    /// a prompt's last row.
    pub logits: Buffer,
    /// The embedded tokens, then every branch's input: bf16.
    mixed: Buffer,
    mix: MixScratch,
    gdn: GdnScratch,
    attention: AttentionLayerScratch,
    moe: MoeScratch,
    ple: Option<PleScratch>,
    head: LinearScratch,
    captures: Option<Captures>,
}

impl Scratch {
    pub fn captures(&self) -> Option<&Captures> {
        self.captures.as_ref()
    }
}

impl States {
    /// Empty states of `lanes` lanes, each for up to `tokens` tokens.
    pub fn new(device: &Device, dims: &Dimensions, lanes: usize, tokens: u32) -> Result<Self> {
        Ok(Self {
            gdn: GdnStates::new(device, dims, lanes)?,
            kv: KvStates::new(device, dims, lanes, tokens)?,
            ple: PleStates::new(device, dims, lanes)?,
        })
    }

    /// Empties the lanes, which keep their room. No step may be running.
    pub fn reset(&mut self) -> Result<()> {
        self.gdn.reset()?;
        self.kv.reset();
        self.ple.reset()
    }

    /// What brings a lane back to the tokens it holds with [`Self::restore`]:
    /// not after a decode step, nor while a step is running.
    pub fn checkpoint(&self, lane: usize) -> Result<Checkpoint> {
        Ok(Checkpoint {
            gdn: self.gdn.checkpoint(lane)?,
            kv: self.kv.checkpoint(lane)?,
            ple: self.ple.checkpoint(lane)?,
        })
    }

    /// Goes back to a [`Self::checkpoint`] of the lane, which since then has
    /// taken only tokens after it: going back to one ends those after it. No
    /// step may be running.
    pub fn restore(&mut self, lane: usize, checkpoint: &Checkpoint) -> Result<()> {
        self.gdn.restore(lane, &checkpoint.gdn)?;
        self.kv.restore(lane, &checkpoint.kv)?;
        self.ple.restore(lane, &checkpoint.ple)
    }

    /// Keeps rows of each lane of the last step, a bit each: the path to one of
    /// them. `graph` must run after the step's own and before the next
    /// step's.
    pub fn accept(
        &mut self,
        device: &Device,
        graph: &mut CommandGraph,
        step: &Step,
        paths: &[u32],
    ) -> Result<()> {
        self.kv.accept(device, graph, &step.kv, paths)?;
        self.ple.accept(device, graph, &step.ple, paths)?;
        for (of_step, &path) in step.ple.lanes.iter().zip(paths) {
            self.gdn.accept(of_step.lane, path)?;
        }
        Ok(())
    }

    /// Whether the lane takes a [`Model::prompt`]: not after a decode step.
    pub fn takes_prompt(&self, lane: usize) -> bool {
        self.gdn.takes_prompt(lane)
    }

    /// Goes on from the rows of the last [`Model::prompt`], whose graph writes
    /// all they leave: it must have been started, and may still run.
    pub fn keep_prompt(&mut self, step: &Step) {
        self.kv.keep_prefill(&step.kv);
        self.ple.keep_prefill(&step.ple);
        for of_step in &step.kv.lanes {
            self.gdn.keep_prefill(of_step.lane);
        }
    }
}

impl<'a> Model<'a> {
    pub fn load(device: &Device, file: &'a GgufFile) -> Result<Self> {
        let dims = Dimensions::from_metadata(&file.header().metadata)?;
        let loader = WeightLoader::new(device, file, &dims);
        Ok(Self {
            layers: (0..dims.layers)
                .map(|layer| loader.layer(layer))
                .collect::<Result<_>>()?,
            head: loader.head()?,
            mode: RowMode::default(),
            embedding: loader.embedding()?,
            table: PleTable::open(file, &dims)?,
            cores: device.capabilities().gpu_cores,
            dims,
        })
    }

    /// Scratch for steps of up to `lanes` lanes of up to `tokens` tokens, and
    /// `rows` rows in all, or prompts of as many.
    pub fn scratch(
        &self,
        device: &Device,
        lanes: usize,
        rows: u32,
        tokens: u32,
    ) -> Result<Scratch> {
        let mixes = self
            .layers
            .iter()
            .flat_map(|l| [&l.mixer_hyper, &l.moe_hyper]);
        let mixes: Vec<_> = mixes
            .chain([&self.head.hyper])
            .map(|weights| self.mix(weights))
            .collect();
        let (mut gdn, mut attention) = (Vec::new(), Vec::new());
        for (index, layer) in (0..).zip(&self.layers) {
            match &layer.mixer {
                MixerWeights::Gdn(weights) => gdn.push(GdnLayer {
                    weights,
                    index: self.dims.gdn_index(index),
                    linear: self.linear(),
                }),
                MixerWeights::Attention(weights) => attention.push(AttentionLayer {
                    dims: &self.dims,
                    weights,
                    index: self.dims.attention_index(index),
                    linear: self.linear(),
                }),
            }
        }
        let head = [(self.linear(), vec![&self.head.output], self.dims.vocabulary)];
        let held = Rows { device, rows };
        let logit_rows = rows.min(lanes as u32 * MAX_BLOCK_ROWS);
        let logits = Rows {
            device,
            rows: logit_rows,
        };
        let ple = self.layers.iter().find_map(|l| self.ple(l));
        Ok(Scratch {
            residual: Residual {
                streams: held.f32(self.dims.stream_width())?,
                weights: held.f32(self.dims.streams)?,
                branch: held.bf16(self.dims.hidden)?,
            },
            logits: logits.f32(self.dims.vocabulary)?,
            mixed: held.bf16(self.dims.hidden)?,
            mix: MixLayer::scratch(&mixes, device, rows)?,
            gdn: GdnLayer::scratch(&gdn, device, rows)?,
            attention: AttentionLayer::scratch(&attention, device, lanes, rows, tokens)?,
            moe: MoeScratch::new(device, &self.dims, rows)?,
            ple: ple.map(|l| l.scratch(device, rows)).transpose()?,
            head: linear_scratch(device, head.into_iter(), logit_rows)?,
            captures: None,
        })
    }

    /// Has the steps leave the outputs of `layers` in `scratch`, one of
    /// [`Self::scratch`] for as many `rows`.
    pub fn capturing(
        &self,
        device: &Device,
        scratch: Scratch,
        layers: &[u32],
        rows: u32,
    ) -> Result<Scratch> {
        if let Some(last) = layers.iter().find(|&&l| l + 1 >= self.dims.layers) {
            let what = format!("the output of layer {last}, which no mixer reads");
            return Err(ModelError::Unsupported(what));
        }
        let width = layers.len() as u32 * self.dims.hidden;
        let captures = Captures {
            rows: Rows { device, rows }.bf16(width)?,
            layers: layers.to_vec(),
        };
        Ok(Scratch {
            captures: Some(captures),
            ..scratch
        })
    }

    /// The next step of `lanes`, each of which takes its `tokens`, one after
    /// another. Until [`States::accept`], another step of a lane replaces this
    /// one.
    pub fn step(
        &self,
        device: &Device,
        states: &mut States,
        lanes: &[usize],
        tokens: &[&[u32]],
    ) -> Result<Step> {
        let chain = |tokens: &&[u32]| Tree::chain(tokens.len() as u32);
        let trees: Result<Vec<_>> = tokens.iter().map(chain).collect();
        self.step_trees(device, states, lanes, tokens, &trees?)
    }

    /// The same, of tokens that follow one another as each lane's tree has
    /// them: of any other than a chain in [`RowMode::Independent`] alone.
    pub fn step_trees(
        &self,
        device: &Device,
        states: &mut States,
        lanes: &[usize],
        tokens: &[&[u32]],
        trees: &[Tree],
    ) -> Result<Step> {
        let rows: Vec<u32> = trees.iter().map(Tree::rows).collect();
        let refused = !rows
            .iter()
            .copied()
            .eq(tokens.iter().map(|t| t.len() as u32));
        let shared = self.mode == RowMode::Shared;
        if refused || shared && !trees.iter().all(Tree::is_chain) {
            return Err(ModelError::Unsupported(format!("trees of {rows:?} rows")));
        }
        let tokens = tokens.concat();
        self.check_tokens(&tokens)?;
        let block = match self.mode {
            RowMode::Shared => Block::chains(device, &rows)?,
            RowMode::Independent => Block::rows_apart(device, trees)?,
        };
        let table = &self.table;
        Ok(Step {
            kv: states.kv.step(device, lanes, block.clone())?,
            gdn: GdnRows::Decode(states.gdn.step(lanes, block.clone())?),
            ple: states
                .ple
                .step(device, table, lanes, &tokens, block.clone())?,
            tokens: device.buffer_with(&tokens)?,
            captured: true,
            block,
        })
    }

    /// The next `tokens` of a lane's prompt, as many as the scratch has rows.
    /// The lane must take one ([`States::takes_prompt`]). Until
    /// [`States::keep_prompt`], another step of the lane replaces this one.
    pub fn prompt(
        &self,
        device: &Device,
        states: &mut States,
        lane: usize,
        tokens: &[u32],
    ) -> Result<Step> {
        self.check_tokens(tokens)?;
        let block = Block::prompt(device, tokens.len() as u32)?;
        let table = &self.table;
        Ok(Step {
            kv: states.kv.prefill(device, lane, block.clone())?,
            gdn: GdnRows::Prompt(states.gdn.prefill(lane, block.rows())?),
            ple: states
                .ple
                .prefill(device, table, lane, tokens, block.clone())?,
            tokens: device.buffer_with(tokens)?,
            captured: true,
            block,
        })
    }

    fn check_tokens(&self, tokens: &[u32]) -> Result<()> {
        match tokens.iter().find(|&&t| t >= self.dims.vocabulary) {
            Some(token) => Err(ModelError::Unsupported(format!("token {token}"))),
            None => Ok(()),
        }
    }

    /// The logits of every row of a decode step, or of a prompt's last.
    pub fn decode(&self, graph: &mut CommandGraph, step: &Step, scratch: &Scratch) -> Result<()> {
        self.decode_first(graph, step, scratch)?;
        self.decode_rest(graph, step, scratch)
    }

    /// What of [`Self::decode`] the GPU can run while [`Self::decode_rest`] is
    /// put together: the embedding and [`FIRST_LAYERS`].
    pub fn decode_first(
        &self,
        graph: &mut CommandGraph,
        step: &Step,
        scratch: &Scratch,
    ) -> Result<()> {
        self.embed(graph, step, scratch);
        for index in 0..FIRST_LAYERS {
            self.decode_layer(graph, index, step, scratch)?;
        }
        Ok(())
    }

    /// The layers after those of [`Self::decode_first`], and the logits.
    pub fn decode_rest(
        &self,
        graph: &mut CommandGraph,
        step: &Step,
        scratch: &Scratch,
    ) -> Result<()> {
        for index in FIRST_LAYERS..self.layers.len() {
            self.decode_layer(graph, index, step, scratch)?;
        }
        self.decode_head(graph, step, scratch)
    }

    /// Starts every stream with the step's embedded tokens, and the tables its
    /// attention layers share.
    pub fn embed(&self, graph: &mut CommandGraph, step: &Step, scratch: &Scratch) {
        let rows = step.block.rows();
        let output = &scratch.mixed;
        self.embed_tokens(graph, &step.tokens, output, rows);
        self.hyper()
            .init(graph, output, &scratch.residual.streams, rows);
        step.kv.rope_tables(graph);
    }

    /// The embedded `tokens`, bf16.
    pub fn embed_tokens(
        &self,
        graph: &mut CommandGraph,
        tokens: &Buffer,
        output: &Buffer,
        rows: u32,
    ) {
        let (weights, dims) = (&self.embedding, &self.dims);
        let (vocabulary, hidden) = (dims.vocabulary, dims.hidden);
        embed_iq4_nl(graph, tokens, weights, output, rows, vocabulary, hidden);
    }

    /// Runs a layer after the one before it. Where [`Self::defers_combine`],
    /// its last branch is left for the next mix to add.
    pub fn decode_layer(
        &self,
        graph: &mut CommandGraph,
        index: usize,
        step: &Step,
        scratch: &Scratch,
    ) -> Result<()> {
        let layer = &self.layers[index];
        let rows = step.block.rows();
        let (residual, mixed) = (&scratch.residual, &scratch.mixed);
        if let (Some(ple), Some(scratch)) = (self.ple(layer), &scratch.ple) {
            ple.decode(graph, &step.ple, &residual.streams, scratch)?;
        }
        let combines = index > 0 && self.defers_combine(index - 1);
        // The rows the mixer reads, and its first projection's table of them.
        let mix = |graph: &mut CommandGraph, table: Option<InputTable<'_>>| {
            let mix = self.mix(&layer.mixer_hyper);
            mix.decode(graph, rows, residual, combines, mixed, table, &scratch.mix)?;
            if let Some(captures) = scratch.captures.as_ref().filter(|_| step.captured) {
                self.capture(graph, index as u32, mixed, captures, rows);
            }
            Ok::<_, ModelError>(MixerInput {
                rows: mixed,
                tabulated: table.is_some(),
            })
        };
        let linear = self.linear();
        match &layer.mixer {
            MixerWeights::Gdn(weights) => {
                let layer = GdnLayer {
                    weights,
                    index: self.dims.gdn_index(index as u32),
                    linear,
                };
                let (output, scratch) = (&residual.branch, &scratch.gdn);
                let input = mix(graph, layer.input_table(rows, scratch)?)?;
                match &step.gdn {
                    GdnRows::Decode(step) => layer.decode(graph, step, input, output, scratch)?,
                    GdnRows::Prompt(step) => layer.prefill(graph, step, input, output, scratch)?,
                }
            }
            MixerWeights::Attention(weights) => {
                let layer = AttentionLayer {
                    dims: &self.dims,
                    weights,
                    index: self.dims.attention_index(index as u32),
                    linear,
                };
                let (output, scratch) = (&residual.branch, &scratch.attention);
                let input = mix(graph, layer.input_table(rows, scratch)?)?;
                layer.decode(graph, &step.kv, input, output, scratch)?;
                // Ten long attention layers in one command buffer could pass
                // the time macOS gives it.
                if step.block.is_prompt() {
                    graph.cut();
                }
            }
        }
        // The experts and their routes read the rows themselves.
        self.mix(&layer.moe_hyper).decode(
            graph,
            rows,
            residual,
            true,
            mixed,
            None,
            &scratch.mix,
        )?;
        MoeLayer {
            dims: &self.dims,
            weights: &layer.moe,
            mode: self.mode,
        }
        .decode(graph, rows, mixed, &residual.branch, &scratch.moe)?;
        if !self.defers_combine(index) {
            let Residual {
                streams,
                weights,
                branch,
            } = residual;
            self.hyper().combine(graph, streams, branch, weights, rows);
        }
        Ok(())
    }

    /// Keeps the rows that the mixer of layer `index` reads, where a draft
    /// wants them.
    fn capture(
        &self,
        graph: &mut CommandGraph,
        index: u32,
        mixed: &Buffer,
        captures: &Captures,
        rows: u32,
    ) {
        let hidden = self.dims.hidden;
        let slots = (0..).zip(&captures.layers);
        for (slot, _) in slots.filter(|&(_, layer)| layer + 1 == index) {
            let source = RowsAt {
                buffer: mixed,
                row: 0,
                stride: hidden,
                column: 0,
            };
            let kept = RowsAt {
                buffer: &captures.rows,
                row: 0,
                stride: captures.layers.len() as u32 * hidden,
                column: slot * hidden,
            };
            copy_rows(graph, source, kept, rows, hidden);
        }
    }

    /// The logits after the last layer: of a prompt, only its last row's.
    pub fn decode_head(
        &self,
        graph: &mut CommandGraph,
        step: &Step,
        scratch: &Scratch,
    ) -> Result<()> {
        let Scratch {
            residual, mixed, ..
        } = scratch;
        let rows = step.block.rows();
        let (rows, residual) = if step.block.is_prompt() {
            (1, &self.residual_row(residual, rows - 1)?)
        } else {
            (rows, residual)
        };
        let combines = self.defers_combine(self.layers.len() - 1);
        let (linear, output) = (self.linear(), [&self.head.output]);
        let table = linear.input_table(&output, rows, &scratch.head)?;
        self.mix(&self.head.hyper).decode(
            graph,
            rows,
            residual,
            combines,
            mixed,
            table,
            &scratch.mix,
        )?;
        linear.project(
            graph,
            &output,
            Input::tabulated_or(table.is_some(), mixed),
            Target::f32(&scratch.logits, self.dims.vocabulary),
            rows,
            &scratch.head,
        )
    }

    /// One row of the residual.
    fn residual_row(&self, residual: &Residual, row: u32) -> Result<Residual> {
        let view = |buffer: &Buffer, columns: u32, element: usize| {
            let bytes = columns as usize * element;
            buffer.view(row as usize * bytes, bytes)
        };
        Ok(Residual {
            streams: view(&residual.streams, self.dims.stream_width(), 4)?,
            weights: view(&residual.weights, self.dims.streams, 4)?,
            branch: view(&residual.branch, self.dims.hidden, 2)?,
        })
    }

    /// Whether the mix after a layer adds the layer's last branch, folded into
    /// its norm: unless the next layer's n-gram embedding reads the streams.
    pub fn defers_combine(&self, index: usize) -> bool {
        self.layers.get(index + 1).is_none_or(|l| l.ple.is_none())
    }

    fn mix<'w>(&self, weights: &'w HyperWeights) -> MixLayer<'w> {
        MixLayer {
            weights,
            hyper: self.hyper(),
            linear: self.linear(),
        }
    }

    fn ple<'w>(&'w self, layer: &'w LayerWeights) -> Option<PleLayer<'w>> {
        layer.ple.as_ref().map(|weights| PleLayer {
            dims: &self.dims,
            weights,
            linear: self.linear(),
        })
    }

    fn hyper(&self) -> HyperOps {
        HyperOps {
            rank: self.dims.hyper_rank,
            cores: self.cores,
        }
    }

    fn linear(&self) -> LinearOps {
        LinearOps {
            cores: self.cores,
            mode: self.mode,
        }
    }
}
