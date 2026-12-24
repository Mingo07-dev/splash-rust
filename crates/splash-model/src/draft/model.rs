//! The draft's passes: the target's rows into its rings, then a proposal.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/model/DFlashDraft.cpp (Apache-2.0; see NOTICE). Changes: one lane;
//! a decode step's rows and a prompt's go into the rings by the same graph.

use std::path::Path;

use splash_metal::{Buffer, CommandGraph, Device};

use super::DraftDimensions;
use super::weights::{ConvWeights, DraftLayerWeights, DraftWeights};
use crate::ops::{
    ConvStage, DRAFT_PAIRS, DRAFT_ROWS, DRAFT_WINDOW, DraftAttentionScratch, DraftRing, HeadNorms,
    Input, Lattice, LinearOps, LinearScratch, Rotation, SelectorScratch, Target, draft_attention,
    draft_context, draft_conv, draft_rope_tables, draft_select, rms_norm,
};
use crate::qwen4::graph::Model;
use crate::qwen4::layers::{Rows, linear_scratch};
use crate::qwen4::weights::{MlpWeights, Planes};
use crate::selection::RowMode;
use crate::{ModelError, Result};

/// A draft for one target, whose embedding and vocabulary head it shares.
pub struct Draft {
    pub dims: DraftDimensions,
    pub weights: DraftWeights,
    /// The key and value rows of each layer's packed projection.
    context_kv: Vec<Planes>,
    inverse_frequencies: Buffer,
    linear: LinearOps,
}

/// The last rows of a sequence's context, by layer.
#[derive(Clone, Debug)]
pub struct DraftContext {
    pub rings: Vec<DraftRing>,
    /// Tokens before the next proposal's first row.
    length: u32,
}

/// What the passes of one graph share, and the candidates it leaves.
pub struct DraftScratch {
    pub selector: SelectorScratch,
    /// f32 logits of a proposal's rows.
    pub logits: Buffer,
    /// Rows of the target its passes take at once.
    context_rows: u32,
    /// Context rows, then their norm; a layer's keys and values.
    context: Buffer,
    context_normed: Buffer,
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

/// A copy of a [`DraftContext`], 10 MiB.
#[derive(Clone, Debug)]
pub struct DraftCheckpoint {
    /// Keys and values by layer.
    rings: Vec<[Vec<u8>; 2]>,
    length: u32,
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
        })
    }

    pub fn restore(&mut self, checkpoint: &DraftCheckpoint) -> Result<()> {
        for (ring, [keys, values]) in self.rings.iter().zip(&checkpoint.rings) {
            ring.keys.write(keys)?;
            ring.values.write(values)?;
        }
        self.length = checkpoint.length;
        Ok(())
    }
}

impl Draft {
    /// The draft in `folder`, which must have been made for `target`.
    pub fn load(device: &Device, folder: &Path, target: &Model<'_>) -> Result<Self> {
        let dims = DraftDimensions::read(folder, &target.dims)?;
        let weights = DraftWeights::load(device, folder, &dims)?;
        let queries = dims.heads * dims.head;
        let layers = weights.layers.iter();
        Ok(Self {
            context_kv: layers
                .map(|l| l.qkv.rows_from(queries))
                .collect::<Result<_>>()?,
            inverse_frequencies: device.buffer_with(&dims.inverse_frequencies())?,
            linear: LinearOps {
                cores: device.capabilities().gpu_cores,
                // Its rounding decides which tokens are tried, not which are kept.
                mode: RowMode::Shared,
            },
            dims,
            weights,
        })
    }

    pub fn context(&self, device: &Device) -> Result<DraftContext> {
        let rings = self.weights.layers.iter().map(|_| DraftRing::new(device));
        Ok(DraftContext {
            rings: rings.collect::<Result<_>>()?,
            length: 0,
        })
    }

    /// Scratch for proposals, and for passes of up to `rows` of the target's
    /// rows.
    pub fn scratch(&self, device: &Device, target: &Model<'_>, rows: u32) -> Result<DraftScratch> {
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
        let head = [&target.head.output, &self.weights.selector.hidden];
        let layers = self.weights.layers.iter().flat_map(|l| {
            let (attention, mlp) = (&l.attention_conv.kernel, &l.mlp_conv.kernel);
            let MlpWeights { gate, up, down } = &l.mlp;
            [attention, &l.qkv, &l.output, mlp, gate, up, down]
        });
        let proposal = layers
            .chain(head)
            .map(|planes| (self.linear, vec![planes], planes.rows));
        Ok(DraftScratch {
            selector: SelectorScratch::new(device)?,
            logits: block.f32(d.vocabulary)?,
            context_rows: rows,
            context: held.bf16(d.hidden)?,
            context_normed: held.bf16(d.hidden)?,
            context_kv: held.bf16(2 * self.kv_width())?,
            hidden: block.bf16(d.hidden)?,
            normed: block.bf16(d.hidden)?,
            dynamic: block.bf16(self.weights.layers[0].mlp_conv.kernel.rows)?,
            mixed: block.bf16(d.hidden)?,
            packed: block.bf16(self.weights.layers[0].qkv.rows)?,
            attention: DraftAttentionScratch::new(device)?,
            gate: block.bf16(d.mlp_width)?,
            up: block.bf16(d.mlp_width)?,
            branch: block.bf16(d.hidden)?,
            selected: block.bf16(d.selector_rank)?,
            context_linear,
            linear: linear_scratch(device, proposal, DRAFT_ROWS)?,
        })
    }

    fn kv_width(&self) -> u32 {
        self.dims.kv_heads * self.dims.head
    }

    /// Takes in the target's `rows` first captured rows, those of the tokens
    /// from `start` on. A proposal reads the last [`DRAFT_WINDOW`] tokens
    /// before it: these must have been taken in, older ones need not.
    #[allow(clippy::too_many_arguments)]
    pub fn follow(
        &self,
        graph: &mut CommandGraph,
        device: &Device,
        context: &mut DraftContext,
        captured: &Buffer,
        start: u32,
        rows: u32,
        scratch: &DraftScratch,
    ) -> Result<()> {
        if rows > scratch.context_rows.min(DRAFT_WINDOW) {
            let pass = format!("a draft's pass of {rows} rows over its scratch's");
            return Err(ModelError::Unsupported(pass));
        }
        let weights = &self.weights;
        let hidden = self.dims.hidden;
        self.linear.project(
            graph,
            &[&weights.context],
            Input::Rows(captured),
            Target::bf16(&scratch.context, hidden),
            rows,
            &scratch.context_linear,
        )?;
        let normed = &scratch.context_normed;
        rms_norm(graph, &scratch.context, &weights.context_norm, normed, rows);
        let tables = self.tables(graph, device, start, rows)?;
        let layers = weights.layers.iter().zip(&self.context_kv);
        for ((layer, planes), ring) in layers.zip(&context.rings) {
            let packed = &scratch.context_kv;
            self.linear.project(
                graph,
                &[planes],
                Input::Rows(normed),
                Target::bf16(packed, planes.rows),
                rows,
                &scratch.context_linear,
            )?;
            let (norm, rotation) = (&layer.key_norm, tables.rotation());
            draft_context(graph, packed, norm, rotation, ring, start, rows);
        }
        context.length = start + rows;
        Ok(())
    }

    /// Scores what may come after `anchor`, the token after the context's
    /// last: [`Self::lattice`] has it once `graph` has run.
    pub fn propose(
        &self,
        graph: &mut CommandGraph,
        device: &Device,
        target: &Model<'_>,
        context: &DraftContext,
        anchor: u32,
        scratch: &DraftScratch,
    ) -> Result<()> {
        let mut tokens = [self.dims.mask_token; DRAFT_ROWS as usize];
        tokens[0] = anchor;
        let tokens = device.buffer_with(&tokens)?;
        target.embed_tokens(graph, &tokens, &scratch.hidden, DRAFT_ROWS);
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
        rms_norm(graph, hidden, &self.weights.norm, normed, DRAFT_ROWS);
        let head = &target.head.output;
        self.project(graph, head, normed, Target::f32(logits, head.rows), scratch)?;
        self.project_rows(graph, &selector.hidden, normed, selected, scratch)?;
        let pairs = [&selector.predecessor, &selector.successor];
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
        rms_norm(graph, hidden, &layer.attention_norm, normed, DRAFT_ROWS);
        self.convolve(graph, &layer.attention_conv, scratch)?;
        self.project_rows(graph, &layer.qkv, mixed, packed, scratch)?;
        let norms = HeadNorms {
            query: &layer.query_norm,
            key: &layer.key_norm,
        };
        draft_attention(graph, packed, norms, rotation, ring, length, attention);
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
        rms_norm(graph, hidden, &layer.mlp_norm, normed, DRAFT_ROWS);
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
