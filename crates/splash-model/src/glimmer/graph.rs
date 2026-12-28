//! The whole model: tokens in, a row of logits for each out.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/model/MuseGlimmerTarget.cpp and QwenTarget.cpp (Apache-2.0; see
//! NOTICE). Changes: a prompt goes a lane at a time; the submission splits the
//! graph.

use splash_gguf::GgufFile;
use splash_metal::{Buffer, CommandGraph, Device};

use super::Dimensions;
use super::kv::{KvStates, KvStep, LayerKind};
use super::layer::{Layer, LayerScratch, Projection, Reader};
use super::weights::{EmbeddingWeights, HeadWeights, LayerWeights, TokenRows, WeightLoader};
use crate::Result;
use crate::ops::{
    Block, LinearOps, LogitFinish, MAX_BLOCK_ROWS, RowsAt, StreamRows, Target, copy_stream_rows,
    embed_q4_k, embed_q4_k_f32, finish_logits, norm_tokens, replace_stream_rows,
};
use crate::scratch::Rows;
use crate::selection::RowMode;
use crate::target::PictureRows;

#[derive(Debug)]
pub struct Model<'a> {
    pub dims: Dimensions,
    pub layers: Vec<LayerWeights>,
    pub head: HeadWeights,
    /// Of the steps, their scratch and their graphs alike.
    pub mode: RowMode,
    pub(super) embedding: EmbeddingWeights<'a>,
    cores: u32,
}

/// A decode step of some lanes, or a part of one's prompt.
#[derive(Clone, Debug)]
pub struct Step {
    pub block: Block,
    pub kv: KvStep,
    pub(super) tokens: TokenRows,
    pub(super) pictures: Vec<PictureRows>,
}

/// The streams after some layers, kept for a draft.
#[derive(Clone, Debug)]
pub(super) struct Captures {
    /// bf16, for each row of a step the layers' one after the other.
    pub rows: Buffer,
    pub layers: Vec<u32>,
}

/// What the layers of one command graph share, and the logits it leaves.
#[derive(Clone, Debug)]
pub struct Scratch {
    /// f32, a row of the vocabulary for each row of a decode step, or one for
    /// a prompt's last row.
    pub(super) logits: Buffer,
    layers: LayerScratch,
    pub(super) captures: Option<Captures>,
}

impl Scratch {
    /// The fp32 stream that a layer leaves, a row of the hidden width for each
    /// of the step's.
    pub fn stream(&self) -> &Buffer {
        &self.layers.stream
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
            embedding: EmbeddingWeights::open(device, file, &dims)?,
            cores: device.capabilities().gpu_cores,
            dims,
        })
    }

    /// Empty states of `lanes` lanes, each for up to `tokens` tokens.
    pub fn states(&self, device: &Device, lanes: usize, tokens: u32) -> Result<KvStates> {
        let kind = |layer| {
            if self.dims.is_full_attention(layer) {
                LayerKind::Full
            } else {
                LayerKind::Sliding
            }
        };
        let kinds: Vec<_> = (0..self.dims.layers).map(kind).collect();
        let frequencies = self.dims.inverse_frequencies();
        KvStates::new(device, &kinds, &frequencies, lanes, tokens)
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
        let layers: Vec<_> = (0..self.layers.len()).map(|l| self.layer(l)).collect();
        let head = (self.head_reader().projection, self.dims.vocabulary);
        let logits = Rows {
            device,
            rows: rows.min(lanes as u32 * MAX_BLOCK_ROWS),
        };
        Ok(Scratch {
            logits: logits.f32(self.dims.vocabulary)?,
            layers: LayerScratch::new(device, &layers, head, lanes, rows, tokens)?,
            captures: None,
        })
    }

    /// Starts the stream with the step's embedded tokens, as the first layer
    /// takes it, and the tables the layers with a window share.
    pub fn embed(&self, graph: &mut CommandGraph, step: &Step, scratch: &Scratch) -> Result<()> {
        let stream = scratch.layers.stream(&self.dims, step.block.rows());
        let tokens = &step.tokens;
        embed_q4_k_f32(
            graph,
            &tokens.places,
            &tokens.table,
            stream.buffer,
            stream.rows,
            tokens.count,
            self.dims.hidden,
        );
        for picture in &step.pictures {
            self.embed_picture(graph, picture, stream.buffer);
        }
        norm_tokens(graph, stream, &self.embedding.norm.buffer);
        step.kv.rope_tables(graph);
        self.layer(0)
            .reader()
            .normalize(graph, stream, &scratch.layers)?;
        Ok(())
    }

    /// Puts a picture's rows over the embedded ones of the stream.
    fn embed_picture(&self, graph: &mut CommandGraph, picture: &PictureRows, stream: &Buffer) {
        let hidden = self.dims.hidden;
        let at = |buffer, row| RowsAt {
            buffer,
            row,
            stride: hidden,
            column: 0,
        };
        let (from, to) = (at(&picture.rows, 0), at(stream, picture.first));
        replace_stream_rows(graph, from, to, picture.count, hidden);
    }

    /// The embedded `tokens` before their norm, bf16.
    pub fn embed_tokens(
        &self,
        graph: &mut CommandGraph,
        device: &Device,
        tokens: &[u32],
        output: &Buffer,
    ) -> Result<()> {
        let TokenRows {
            table,
            places,
            count,
        } = &self.embedding.rows(device, tokens)?;
        embed_q4_k(
            graph,
            places,
            table,
            output,
            *count,
            *count,
            self.dims.hidden,
        );
        Ok(())
    }

    /// Runs a layer after the one before it. The last one of a decode step
    /// leaves the head's input.
    pub fn decode_layer(
        &self,
        graph: &mut CommandGraph,
        index: usize,
        step: &Step,
        scratch: &Scratch,
    ) -> Result<()> {
        let is_prompt = step.block.is_prompt();
        let next = if index + 1 < self.layers.len() {
            Some(self.layer(index + 1).reader())
        } else {
            (!is_prompt).then(|| self.head_reader())
        };
        self.layer(index)
            .decode(graph, &step.kv, next.as_ref(), &scratch.layers)?;
        if let Some(captures) = &scratch.captures {
            self.capture(graph, index as u32, step.block.rows(), scratch, captures);
        }
        // All layers in one command buffer would pass the time macOS gives it.
        if is_prompt {
            graph.cut();
        }
        Ok(())
    }

    /// Keeps the stream after layer `index`, where a draft wants it.
    fn capture(
        &self,
        graph: &mut CommandGraph,
        index: u32,
        rows: u32,
        scratch: &Scratch,
        captures: &Captures,
    ) {
        let hidden = self.dims.hidden;
        let slots = (0..).zip(&captures.layers);
        for (slot, _) in slots.filter(|&(_, &layer)| layer == index) {
            let source = RowsAt {
                buffer: scratch.stream(),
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
            copy_stream_rows(graph, source, kept, rows, hidden);
        }
    }

    /// The logits after the last layer: of a prompt, only its last row's.
    pub fn decode_head(
        &self,
        graph: &mut CommandGraph,
        step: &Step,
        scratch: &Scratch,
    ) -> Result<()> {
        let layers = &scratch.layers;
        let reader = self.head_reader();
        let rows = step.block.rows();
        let (rows, input) = if step.block.is_prompt() {
            let bytes = self.dims.hidden as usize * size_of::<f32>();
            let last = StreamRows {
                buffer: &layers.stream.view((rows - 1) as usize * bytes, bytes)?,
                width: self.dims.hidden,
                rows: 1,
            };
            (1, reader.normalize(graph, last, layers)?)
        } else {
            (rows, reader.input(rows, layers)?)
        };
        let vocabulary = self.dims.vocabulary;
        let target = Target::f32(&scratch.logits, vocabulary);
        reader
            .projection
            .decode(graph, input, None, target, rows, &layers.linear)?;
        let finish = LogitFinish {
            vocabulary,
            tokens: vocabulary,
            softcap: self.dims.logit_softcap,
        };
        finish_logits(graph, &scratch.logits, rows, finish);
        Ok(())
    }

    fn layer(&self, index: usize) -> Layer<'_> {
        Layer {
            dims: &self.dims,
            weights: &self.layers[index],
            index: index as u32,
            linear: self.linear(),
        }
    }

    /// What reads the stream after the last layer.
    fn head_reader(&self) -> Reader<'_> {
        Reader {
            norm: &self.head.norm,
            projection: Projection::new(self.linear(), vec![&self.head.output]),
        }
    }

    fn linear(&self) -> LinearOps {
        LinearOps {
            cores: self.cores,
            mode: self.mode,
        }
    }
}
