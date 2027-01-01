//! The draft's passes: the target's rows into its rings, then a proposal.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/model/DFlashDraft.cpp (Apache-2.0; see NOTICE). Changes: one lane;
//! a decode step's rows and a prompt's go into the rings by the same graph.

use std::path::Path;

use splash_gguf::GgufFile;
use splash_metal::{Buffer, CommandGraph, Device};

use super::DraftDimensions;
use super::dimensions::StoredProjections;
use super::vocabulary::{DraftHead, WINDOW, narrowest};
use super::weights::{ConvWeights, DraftLayerWeights, DraftWeights};
use crate::ops::{
    ConvStage, DRAFT_PAIRS, DRAFT_ROWS, DRAFT_WINDOW, DraftAttention, DraftAttentionScratch,
    DraftRing, HeadNorms, Input, Lattice, LinearOps, LinearScratch, Rotation, SelectorScratch,
    Target, draft_conv, draft_rope_tables, draft_select, rms_norm_with,
};
use crate::planes::{Floats, MlpWeights, Planes};
use crate::scratch::{Rows, linear_scratch};
use crate::selection::RowMode;
use crate::target::DraftTarget;
use crate::{ModelError, Result};

/// A draft for one target, whose embedding and vocabulary head it shares.
pub struct Draft {
    pub dims: DraftDimensions,
    pub weights: DraftWeights,
    /// The key and value rows of each layer's packed projection.
    context_kv: Vec<Planes>,
    /// The target's head over parts of the vocabulary, the smallest first.
    heads: Vec<DraftHead>,
    inverse_frequencies: Buffer,
    attention: DraftAttention,
    /// Its rounding decides which tokens are tried, not which are kept.
    pub linear: LinearOps,
}

/// The last rows of a sequence's context, by layer.
#[derive(Clone, Debug)]
pub struct DraftContext {
    pub rings: Vec<DraftRing>,
    /// Tokens before the next proposal's first row.
    length: u32,
    /// The last of them, as many as choose its vocabulary.
    recent: Vec<u32>,
}

/// What the passes of one graph share, and the candidates it leaves.
pub struct DraftScratch {
    pub selector: SelectorScratch,
    /// f32 logits of a proposal's rows, of the tokens it was made from.
    pub logits: Buffer,
    /// Rows of the target its passes take at once.
    context_rows: u32,
    /// Context rows; a layer's keys and values.
    context: Buffer,
    context_kv: Buffer,
    context_linear: LinearScratch,
    /// A proposal's rows between the layers, and a sublayer's.
    hidden: Buffer,
    normed: Buffer,
    dynamic: Buffer,
    mixed: Buffer,
    packed: Buffer,
    attention: DraftAttentionScratch,
    gate: Buffer,
    up: Buffer,
    branch: Buffer,
    selected: Buffer,
    linear: LinearScratch,
}

/// The rotation of rows at positions that follow each other.
struct Tables {
    cosine: Buffer,
    sine: Buffer,
}

impl Tables {
    fn rotation(&self) -> Rotation<'_> {
        Rotation {
            cosine: &self.cosine,
            sine: &self.sine,
        }
    }
}

/// A copy of a [`DraftContext`]: 10 MiB for Qwen4, 40 for Muse Glimmer.
#[derive(Clone, Debug)]
pub struct DraftCheckpoint {
    /// Keys and values by layer.
    rings: Vec<[Vec<u8>; 2]>,
    length: u32,
    recent: Vec<u32>,
}

impl DraftContext {
    pub fn length(&self) -> u32 {
        self.length
    }

    /// No pass that reads or writes the context may be running, here and in
    /// [`Self::restore`].
    pub fn checkpoint(&self) -> Result<DraftCheckpoint> {
        let copy = |ring: &DraftRing| Ok([ring.keys.read()?, ring.values.read()?]);
        Ok(DraftCheckpoint {
            rings: self.rings.iter().map(copy).collect::<Result<_>>()?,
            length: self.length,
            recent: self.recent.clone(),
        })
    }

    pub fn restore(&mut self, checkpoint: &DraftCheckpoint) -> Result<()> {
        for (ring, [keys, values]) in self.rings.iter().zip(&checkpoint.rings) {
            ring.keys.write(keys)?;
            ring.values.write(values)?;
        }
        self.length = checkpoint.length;
        self.recent.clone_from(&checkpoint.recent);
        Ok(())
    }
}

impl Draft {
    /// The draft in `folder`, which must have been made for `target`, the
    /// model in `file`.
    pub fn load(
        device: &Device,
        folder: &Path,
        file: &GgufFile,
        target: &impl DraftTarget,
    ) -> Result<Self> {
        let heads = target.narrower_heads(device, file)?;
        Self::with_heads(device, folder, target, heads)
    }

    /// The draft in `folder`, which must have been made for `target`, over the
    /// `heads` of parts of its vocabulary, the smallest first, and that of all.
    pub fn with_heads(
        device: &Device,
        folder: &Path,
        target: &impl DraftTarget,
        mut heads: Vec<DraftHead>,
    ) -> Result<Self> {
        let dims = DraftDimensions::read(folder, target.sizes())?;
        let weights = DraftWeights::load(device, folder, &dims)?;
        let queries = dims.heads * dims.head;
        let cores = device.capabilities().gpu_cores;
        let layers = weights.layers.iter();
        heads.push(DraftHead::whole(device, target.vocabulary_head())?);
        let frequencies = target.inverse_frequencies(dims.rope_theta, dims.head / 2);
        Ok(Self {
            context_kv: layers
                .map(|l| l.qkv.rows_in(queries..l.qkv.rows))
                .collect::<Result<_>>()?,
            heads,
            inverse_frequencies: device.buffer_with(&frequencies)?,
            attention: DraftAttention::new(dims.attention(), cores)?,
            linear: LinearOps {
                cores,
                mode: fastest_mode(dims.projections),
            },
            dims,
            weights,
        })
    }

    pub fn context(&self, device: &Device) -> Result<DraftContext> {
        let layers = self.weights.layers.iter();
        let rings = layers.map(|_| self.attention.ring(device));
        Ok(DraftContext {
            rings: rings.collect::<Result<_>>()?,
            length: 0,
            recent: Vec::new(),
        })
    }

    /// Scratch for proposals, and for passes of up to `rows` of the target's
    /// rows.
    pub fn scratch(&self, device: &Device, rows: u32) -> Result<DraftScratch> {
        let d = &self.dims;
        let held = Rows { device, rows };
        let block = Rows {
            device,
            rows: DRAFT_ROWS,
        };
        let context = [(self.linear, vec![&self.weights.context], d.hidden)];
        let kv = |planes| (self.linear, vec![planes], 2 * self.kv_width());
        let context = context.into_iter().chain(self.context_kv.iter().map(kv));
        let context_linear = linear_scratch(device, context, rows)?;
        let layers = self.weights.layers.iter().flat_map(|l| {
            let (attention, mlp) = (&l.attention_conv.kernel, &l.mlp_conv.kernel);
            let MlpWeights { gate, up, down } = &l.mlp;
            [attention, &l.qkv, &l.output, mlp, gate, up, down]
        });
        let proposal = layers
            .chain([&self.weights.selector.hidden])
            .map(|planes| (self.linear, vec![planes], planes.rows));
        let heads = self.heads.iter();
        let heads = heads.map(|h| (self.linear, h.segments(), h.columns.count));
        Ok(DraftScratch {
            selector: SelectorScratch::new(device)?,
            logits: block.f32(d.vocabulary)?,
            context_rows: rows,
            context: held.bf16(d.hidden)?,
            context_kv: held.bf16(2 * self.kv_width())?,
            hidden: block.bf16(d.hidden)?,
            normed: block.bf16(d.hidden)?,
            dynamic: block.bf16(self.weights.layers[0].mlp_conv.kernel.rows)?,
            mixed: block.bf16(d.hidden)?,
            packed: block.bf16(self.weights.layers[0].qkv.rows)?,
            attention: self.attention.scratch(device)?,
            gate: block.bf16(d.mlp_width)?,
            up: block.bf16(d.mlp_width)?,
            branch: block.bf16(d.hidden)?,
            selected: block.bf16(d.selector_rank)?,
            context_linear,
            linear: linear_scratch(device, proposal.chain(heads), DRAFT_ROWS)?,
        })
    }

    fn kv_width(&self) -> u32 {
        self.dims.kv_heads * self.dims.head
    }

    /// Takes in the target's first `captured` rows, those of `tokens`, the first
    /// of them at `start`. A proposal reads the last [`DRAFT_WINDOW`] tokens
    /// before it: these must have been taken in, older ones need not.
    #[allow(clippy::too_many_arguments)]
    pub fn follow(
        &self,
        graph: &mut CommandGraph,
        device: &Device,
        context: &mut DraftContext,
        captured: &Buffer,
        start: u32,
        tokens: &[u32],
        scratch: &DraftScratch,
    ) -> Result<()> {
        let rows = tokens.len() as u32;
        if rows > scratch.context_rows.min(DRAFT_WINDOW) {
            let pass = format!("a draft's pass of {rows} rows over its scratch's");
            return Err(ModelError::Unsupported(pass));
        }
        let weights = &self.weights;
        let (hidden, held) = (self.dims.hidden, &scratch.context);
        self.linear.project(
            graph,
            &[&weights.context],
            Input::Rows(captured),
            Target::bf16(held, hidden),
            rows,
            &scratch.context_linear,
        )?;
        // In place: a thread of the kernel writes only what no other reads.
        let norm = &weights.context_norm;
        self.norm(graph, held, norm, held, rows);
        let tables = self.tables(graph, device, start, rows)?;
        let layers = weights.layers.iter().zip(&self.context_kv);
        for ((layer, planes), ring) in layers.zip(&context.rings) {
            let packed = &scratch.context_kv;
            self.linear.project(
                graph,
                &[planes],
                Input::Rows(held),
                Target::bf16(packed, planes.rows),
                rows,
                &scratch.context_linear,
            )?;
            let (norm, rotation) = (&layer.key_norm, tables.rotation());
            self.attention
                .follow(graph, packed, norm, rotation, ring, start, rows);
        }
        context.length = start + rows;
        context.recent.extend_from_slice(tokens);
        let old = context.recent.len().saturating_sub(WINDOW - 1);
        context.recent.drain(..old);
        Ok(())
    }

    /// Scores what may come after `anchor`, the token after the context's
    /// last: [`Self::lattice`] has it once `graph` has run.
    pub fn propose(
        &self,
        graph: &mut CommandGraph,
        device: &Device,
        target: &impl DraftTarget,
        context: &DraftContext,
        anchor: u32,
        scratch: &DraftScratch,
    ) -> Result<()> {
        let mut tokens = [self.dims.mask_token; DRAFT_ROWS as usize];
        tokens[0] = anchor;
        target.embed_tokens(graph, device, &tokens, &scratch.hidden)?;
        let tables = self.tables(graph, device, context.length, DRAFT_ROWS)?;
        for (layer, ring) in self.weights.layers.iter().zip(&context.rings) {
            let rotation = tables.rotation();
            self.attend(graph, layer, ring, context.length, rotation, scratch)?;
            self.transform(graph, layer, scratch)?;
        }
        let DraftScratch {
            hidden,
            normed,
            logits,
            selected,
            ..
        } = scratch;
        let selector = &self.weights.selector;
        self.norm(graph, hidden, &self.weights.norm, normed, DRAFT_ROWS);
        let head = narrowest(&self.heads, &context.recent, anchor);
        let head = head.ok_or_else(|| ModelError::Unsupported(format!("the token {anchor}")))?;
        head.project(
            graph,
            self.linear,
            normed,
            logits,
            DRAFT_ROWS,
            &scratch.linear,
        )?;
        self.project_rows(graph, &selector.hidden, normed, selected, scratch)?;
        let pairs = [&selector.predecessor, &selector.successor];
        let logits = (logits, &head.columns);
        draft_select(graph, logits, selected, pairs, anchor, &scratch.selector);
        Ok(())
    }

    /// What the last [`Self::propose`] scored.
    pub fn lattice(&self, scratch: &DraftScratch) -> Result<Lattice> {
        scratch.selector.read()
    }

    /// Adds a layer's attention to the proposal's rows.
    fn attend(
        &self,
        graph: &mut CommandGraph,
        layer: &DraftLayerWeights,
        ring: &DraftRing,
        length: u32,
        rotation: Rotation<'_>,
        scratch: &DraftScratch,
    ) -> Result<()> {
        let DraftScratch {
            hidden,
            normed,
            mixed,
            packed,
            attention,
            branch,
            ..
        } = scratch;
        self.norm(graph, hidden, &layer.attention_norm, normed, DRAFT_ROWS);
        self.convolve(graph, &layer.attention_conv, scratch)?;
        self.project_rows(graph, &layer.qkv, mixed, packed, scratch)?;
        let norms = HeadNorms {
            query: &layer.query_norm,
            key: &layer.key_norm,
        };
        self.attention
            .attend(graph, packed, norms, rotation, ring, length, attention);
        self.project_rows(graph, &layer.output, &attention.queries, branch, scratch)?;
        add_convolved(graph, &layer.attention_conv, scratch);
        Ok(())
    }

    /// Adds a layer's MLP to the proposal's rows.
    fn transform(
        &self,
        graph: &mut CommandGraph,
        layer: &DraftLayerWeights,
        scratch: &DraftScratch,
    ) -> Result<()> {
        let DraftScratch {
            hidden,
            normed,
            mixed,
            gate,
            up,
            branch,
            ..
        } = scratch;
        let mlp = &layer.mlp;
        self.norm(graph, hidden, &layer.mlp_norm, normed, DRAFT_ROWS);
        self.convolve(graph, &layer.mlp_conv, scratch)?;
        self.project_rows(graph, &mlp.gate, mixed, gate, scratch)?;
        // The gate's projection has just tabulated the same rows.
        self.linear.project_gated(
            graph,
            &[&mlp.up],
            Input::Table,
            Some(gate),
            Target::bf16(up, mlp.up.rows),
            DRAFT_ROWS,
            &scratch.linear,
        )?;
        self.project_rows(graph, &mlp.down, up, branch, scratch)?;
        add_convolved(graph, &layer.mlp_conv, scratch);
        Ok(())
    }

    /// The convolution before a sublayer: its normed rows to its mixed ones.
    fn convolve(
        &self,
        graph: &mut CommandGraph,
        weights: &ConvWeights,
        scratch: &DraftScratch,
    ) -> Result<()> {
        let DraftScratch {
            normed,
            dynamic,
            mixed,
            ..
        } = scratch;
        self.project_rows(graph, &weights.kernel, normed, dynamic, scratch)?;
        let stage = ConvStage::Before;
        draft_conv(graph, normed, dynamic, &weights.base, stage, mixed);
        Ok(())
    }

    fn norm(
        &self,
        graph: &mut CommandGraph,
        input: &Buffer,
        weight: &Floats,
        output: &Buffer,
        rows: u32,
    ) {
        rms_norm_with(graph, self.dims.norm_epsilon, input, weight, output, rows);
    }

    fn project_rows(
        &self,
        graph: &mut CommandGraph,
        planes: &Planes,
        input: &Buffer,
        output: &Buffer,
        scratch: &DraftScratch,
    ) -> Result<()> {
        let target = Target::bf16(output, planes.rows);
        self.project(graph, planes, input, target, scratch)
    }

    /// A projection of the proposal's rows.
    fn project(
        &self,
        graph: &mut CommandGraph,
        planes: &Planes,
        input: &Buffer,
        target: Target<'_>,
        scratch: &DraftScratch,
    ) -> Result<()> {
        let (input, linear) = (Input::Rows(input), &scratch.linear);
        self.linear
            .project(graph, &[planes], input, target, DRAFT_ROWS, linear)
    }

    /// The rotation of `rows` rows from the position `start` on.
    fn tables(
        &self,
        graph: &mut CommandGraph,
        device: &Device,
        start: u32,
        rows: u32,
    ) -> Result<Tables> {
        let positions: Vec<u32> = (start..start + rows).collect();
        let positions = device.buffer_with(&positions)?;
        let held = Rows { device, rows };
        let (cosine, sine) = (held.f32(DRAFT_PAIRS)?, held.f32(DRAFT_PAIRS)?);
        let frequencies = &self.inverse_frequencies;
        draft_rope_tables(graph, &positions, frequencies, &cosine, &sine, rows);
        Ok(Tables { cosine, sine })
    }
}

/// The mode whose tiles are the fastest for projections stored so.
fn fastest_mode(projections: StoredProjections) -> RowMode {
    match projections {
        StoredProjections::Bf16 | StoredProjections::Nvfp4 => RowMode::Shared,
        // The wide tile takes them.
        StoredProjections::FractionalQ4 => RowMode::Independent,
    }
}

/// The convolution after a sublayer, from its branch, added to the proposal's
/// rows.
fn add_convolved(graph: &mut CommandGraph, weights: &ConvWeights, scratch: &DraftScratch) {
    let DraftScratch {
        hidden,
        dynamic,
        branch,
        ..
    } = scratch;
    let stage = ConvStage::After { residual: hidden };
    draft_conv(graph, branch, dynamic, &weights.base, stage, hidden);
}
