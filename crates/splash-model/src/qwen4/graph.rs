//! The whole model: tokens in, a row of logits for each out.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/model/Qwen4ExpTarget.cpp (Apache-2.0; see NOTICE). Changes: only
//! decode steps, which also feed a prompt; the submission splits the graph.

use splash_gguf::GgufFile;
use splash_metal::{Buffer, CommandGraph, Device};

use super::Dimensions;
use super::kv::{KvStates, KvStep};
use super::layers::{
    AttentionLayer, AttentionLayerScratch, GdnLayer, GdnScratch, MixLayer, MixScratch, MoeLayer,
    PleLayer, PleScratch, Residual, Rows, linear_scratch,
};
use super::ple::{PleStates, PleStep, PleTable};
use super::state::{GdnStates, GdnStep};
use super::weights::{HeadWeights, HyperWeights, LayerWeights, MixerWeights, WeightLoader};
use crate::ops::{
    Block, HyperOps, Input, LinearOps, LinearScratch, MoeScratch, Target, embed_iq4_nl,
};
use crate::{ModelError, Result};

/// A model's weights, but for the n-gram table: that stays in the GGUF.
#[derive(Debug)]
pub struct Model<'a> {
    pub dims: Dimensions,
    pub layers: Vec<LayerWeights>,
    pub head: HeadWeights,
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

/// A step of some lanes.
#[derive(Clone, Debug)]
pub struct Step {
    pub block: Block,
    pub gdn: GdnStep,
    pub kv: KvStep,
    pub ple: PleStep,
    tokens: Buffer,
}

/// What the layers of one command graph share, and the logits it leaves.
#[derive(Clone, Debug)]
pub struct Scratch {
    pub residual: Residual,
    /// f32, a row of the vocabulary for each row of the step.
    pub logits: Buffer,
    /// The embedded tokens, then every branch's input: bf16.
    mixed: Buffer,
    mix: MixScratch,
    gdn: GdnScratch,
    attention: AttentionLayerScratch,
    moe: MoeScratch,
    ple: Option<PleScratch>,
    head: LinearScratch,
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

    /// Keeps rows of each lane of the last step, a bit each: a path from its
    /// first row on. `graph` must run after the step's own and before the next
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
            embedding: loader.embedding()?,
            table: PleTable::open(file, &dims)?,
            cores: device.capabilities().gpu_cores,
            dims,
        })
    }

    /// Scratch for steps of up to `lanes` lanes, and `rows` rows in all.
    pub fn scratch(&self, device: &Device, lanes: usize, rows: u32) -> Result<Scratch> {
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
        let ple = self.layers.iter().find_map(|l| self.ple(l));
        Ok(Scratch {
            residual: Residual {
                streams: held.f32(self.dims.stream_width())?,
                weights: held.f32(self.dims.streams)?,
                branch: held.bf16(self.dims.hidden)?,
            },
            logits: held.f32(self.dims.vocabulary)?,
            mixed: held.bf16(self.dims.hidden)?,
            mix: MixLayer::scratch(&mixes, device, rows)?,
            gdn: GdnLayer::scratch(&gdn, device, rows)?,
            attention: AttentionLayer::scratch(&attention, device, lanes, rows)?,
            moe: MoeScratch::new(device, &self.dims, rows)?,
            ple: ple.map(|l| l.scratch(device, rows)).transpose()?,
            head: linear_scratch(device, head.into_iter(), rows)?,
        })
    }

    /// The next step of `lanes`, each of which takes its `tokens`. Until
    /// [`States::accept`], another step of a lane replaces this one.
    pub fn step(
        &self,
        device: &Device,
        states: &mut States,
        lanes: &[usize],
        tokens: &[&[u32]],
    ) -> Result<Step> {
        let rows: Vec<u32> = tokens.iter().map(|t| t.len() as u32).collect();
        let tokens = tokens.concat();
        if let Some(token) = tokens.iter().find(|&&t| t >= self.dims.vocabulary) {
            return Err(ModelError::Unsupported(format!("token {token}")));
        }
        let block = Block::chains(device, &rows)?;
        let table = &self.table;
        Ok(Step {
            kv: states.kv.step(device, lanes, block.clone())?,
            gdn: states.gdn.step(lanes, block.clone())?,
            ple: states
                .ple
                .step(device, table, lanes, &tokens, block.clone())?,
            tokens: device.buffer_with(&tokens)?,
            block,
        })
    }

    /// The logits of every row of the step.
    pub fn decode(&self, graph: &mut CommandGraph, step: &Step, scratch: &Scratch) -> Result<()> {
        self.embed(graph, step, scratch);
        for index in 0..self.layers.len() {
            self.decode_layer(graph, index, step, scratch)?;
        }
        self.decode_head(graph, step, scratch)
    }

    /// Starts every stream with the step's embedded tokens, and the tables its
    /// attention layers share.
    pub fn embed(&self, graph: &mut CommandGraph, step: &Step, scratch: &Scratch) {
        let rows = step.block.rows();
        let Dimensions {
            vocabulary, hidden, ..
        } = self.dims;
        let (tokens, output) = (&step.tokens, &scratch.mixed);
        embed_iq4_nl(
            graph,
            tokens,
            &self.embedding,
            output,
            rows,
            vocabulary,
            hidden,
        );
        self.hyper()
            .init(graph, output, &scratch.residual.streams, rows);
        step.kv.rope_tables(graph);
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
        self.mix(&layer.mixer_hyper).decode(
            graph,
            rows,
            residual,
            combines,
            mixed,
            &scratch.mix,
        )?;
        let linear = self.linear();
        match &layer.mixer {
            MixerWeights::Gdn(weights) => GdnLayer {
                weights,
                index: self.dims.gdn_index(index as u32),
                linear,
            }
            .decode(graph, &step.gdn, mixed, &residual.branch, &scratch.gdn)?,
            MixerWeights::Attention(weights) => AttentionLayer {
                dims: &self.dims,
                weights,
                index: self.dims.attention_index(index as u32),
                linear,
            }
            .decode(graph, &step.kv, mixed, &residual.branch, &scratch.attention)?,
        }
        self.mix(&layer.moe_hyper)
            .decode(graph, rows, residual, true, mixed, &scratch.mix)?;
        MoeLayer {
            dims: &self.dims,
            weights: &layer.moe,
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

    /// The logits after the last layer.
    pub fn decode_head(
        &self,
        graph: &mut CommandGraph,
        step: &Step,
        scratch: &Scratch,
    ) -> Result<()> {
        let rows = step.block.rows();
        let Scratch {
            residual, mixed, ..
        } = scratch;
        let combines = self.defers_combine(self.layers.len() - 1);
        self.mix(&self.head.hyper)
            .decode(graph, rows, residual, combines, mixed, &scratch.mix)?;
        self.linear().project(
            graph,
            &[&self.head.output],
            Input::Rows(mixed),
            Target::f32(&scratch.logits, self.dims.vocabulary),
            rows,
            &scratch.head,
        )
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
        LinearOps { cores: self.cores }
    }
}
