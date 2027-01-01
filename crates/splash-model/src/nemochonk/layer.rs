//! One layer: a mixer of the rows, then a dense network or experts if it has
//! any, each between a read of the residual streams and a write to them.
//!
//! Translated in part from iansltx/splash (bb82b06f),
//! runtime/model/NemoChonk.cpp (Apache-2.0; see NOTICE). Changes: steps of
//! several rows whose logits are all wanted; nothing goes to the ANE.

use splash_gguf::TensorType;
use splash_metal::{Buffer, CommandGraph, Device};

use super::Dimensions;
use super::graph::Step;
use super::weights::{
    DenseWeights, FeedForwardWeights, GdpWeights, HeadWeights, LayerWeights, MixerWeights,
    MoeWeights, SparseAttentionWeights, outputs,
};
use crate::Result;
use crate::ops::{
    GdpScratch, Input, LatentMoe, LatentMoeScratch, LinearOps, LinearScratch, RowsAt,
    SparseScratch, Target, WideRead, WideRows, WideWrite, attend_keys, clamped_square, copy_rows,
    float_projection, gdp, layer_norm_rows, select_keys, selects, store_keys,
};
use crate::planes::Planes;
use crate::scratch::{Rows, linear_scratch};

/// What a draft reads: the normalized rows that some blocks took. The blocks are
/// the mixers and the networks in the order they run in, then the head.
#[derive(Clone, Debug)]
pub(super) struct Captures {
    /// bf16, for each row of a step the blocks' one after the other.
    pub rows: Buffer,
    pub blocks: Vec<u32>,
}

impl Captures {
    pub fn takes(&self, block: u32) -> bool {
        self.blocks.contains(&block)
    }
}

/// What the layers of a command graph share. The rows between their blocks are
/// bf16 unless they say otherwise.
#[derive(Clone, Debug)]
pub(super) struct LayerScratch {
    /// The fp32 residual streams, a row's one after another.
    pub streams: Buffer,
    /// What the next block reads of them.
    pub normalized: Buffer,
    /// What the experts of the next layer read of them.
    before_mixer: Buffer,
    /// The mixer's queries, keys and values, and its smaller projection: the
    /// GDP's betas and alphas or the indexer's keys.
    packed: Buffer,
    side: Buffer,
    indexer_input: Buffer,
    indexer_queries: Buffer,
    /// fp32.
    indexer_weights: Buffer,
    mixed: Buffer,
    /// Between the two projections of a dense network or of the shared expert.
    inner: Buffer,
    latent: Buffer,
    latent_output: Buffer,
    routed: Buffer,
    /// What a block writes to the streams.
    update: Buffer,
    gdp: GdpScratch,
    attention: SparseScratch,
    moe: LatentMoeScratch,
    pub linear: LinearScratch,
    /// Of the routed experts, which run beside the other blocks.
    routed_linear: LinearScratch,
    pub captures: Option<Captures>,
}

impl LayerScratch {
    /// For the `layers` and the `head` after them, of up to `rows` rows of a
    /// sequence of up to `tokens` tokens.
    pub fn new(
        device: &Device,
        layers: &[Layer<'_>],
        head: &HeadWeights,
        rows: u32,
        tokens: u32,
    ) -> Result<Self> {
        let Layer { dims, linear, .. } = layers[0];
        let joint = layers.iter().map(|layer| {
            let segments = layer.joint();
            (linear, segments.iter().collect(), outputs(segments))
        });
        let single = layers.iter().flat_map(Layer::planes).chain([&head.output]);
        let single = single.map(|p| (linear, vec![p], p.rows));
        let experts = layers.iter().filter_map(Layer::experts);
        let routed = experts.flat_map(|experts| [&experts.latent_down, &experts.latent_up]);
        let held = Rows { device, rows };
        // The widest of the projections that share a buffer.
        let widest = |of: &dyn Fn(&Layer<'_>) -> u32| layers.iter().map(of).max().unwrap_or(0);
        Ok(Self {
            streams: held.f32(dims.streams * dims.hidden)?,
            normalized: held.bf16(dims.hidden)?,
            before_mixer: held.bf16(dims.hidden)?,
            packed: held.bf16(widest(&|layer| outputs(layer.joint())))?,
            side: held.bf16(widest(&|layer| layer.mixer_planes()[0].rows))?,
            indexer_input: held.bf16(dims.hidden)?,
            indexer_queries: held.bf16(dims.indexer_width())?,
            indexer_weights: held.f32(INDEXER_WEIGHTS)?,
            mixed: held.bf16(dims.gdp_width().max(dims.attention_width()))?,
            inner: held.bf16(dims.mlp.max(dims.expert_width))?,
            latent: held.bf16(dims.latent)?,
            latent_output: held.bf16(dims.latent)?,
            routed: held.bf16(dims.hidden)?,
            update: held.bf16(dims.hidden)?,
            gdp: GdpScratch::new(device, dims, rows)?,
            attention: SparseScratch::new(device, dims, rows, tokens)?,
            moe: LatentMoeScratch::new(device, dims, rows)?,
            linear: linear_scratch(device, joint.chain(single), rows)?,
            routed_linear: linear_scratch(device, routed.map(|p| (linear, vec![p], p.rows)), rows)?,
            captures: None,
        })
    }

    /// Keeps the normalized rows if a draft reads what `block` takes.
    pub fn capture(&self, graph: &mut CommandGraph, block: u32, [rows, hidden]: [u32; 2]) {
        let Some(captures) = &self.captures else {
            return;
        };
        let Some(slot) = captures.blocks.iter().position(|&taken| taken == block) else {
            return;
        };
        let source = RowsAt {
            buffer: &self.normalized,
            row: 0,
            stride: hidden,
            column: 0,
        };
        let kept = RowsAt {
            buffer: &captures.rows,
            row: 0,
            stride: captures.blocks.len() as u32 * hidden,
            column: slot as u32 * hidden,
        };
        copy_rows(graph, source, kept, rows, hidden);
    }

    /// Moves the last of the normalized rows to the first one's place.
    pub fn last_first(&self, graph: &mut CommandGraph, [rows, hidden]: [u32; 2]) {
        let at = |row| RowsAt {
            buffer: &self.normalized,
            row,
            stride: hidden,
            column: 0,
        };
        if rows > 1 {
            copy_rows(graph, at(rows - 1), at(0), 1, hidden);
        }
    }

    pub fn wide<'s>(&'s self, dims: &'s Dimensions, rows: u32) -> WideRows<'s> {
        WideRows {
            dims,
            streams: &self.streams,
            rows,
        }
    }
}

/// Outputs of the indexer's fp32 projection.
const INDEXER_WEIGHTS: u32 = 8;

#[derive(Clone, Copy)]
pub(super) struct Layer<'a> {
    pub dims: &'a Dimensions,
    pub weights: &'a LayerWeights,
    /// Its place among the layers of its mixer.
    pub index: usize,
    /// The place of its mixer among the blocks. Its network's is the next.
    pub block: u32,
    pub linear: LinearOps,
}

impl<'a> Layer<'a> {
    /// What the layer reads of the streams before it: for its mixer, and for
    /// its experts if it has any.
    pub fn reads<'s>(&self, scratch: &'s LayerScratch) -> (WideRead<'s>, Option<WideRead<'s>>)
    where
        'a: 's,
    {
        let mixer = WideRead {
            weights: &self.weights.read,
            output: &scratch.normalized,
        };
        let experts = self.experts().map(|weights| WideRead {
            weights: &weights.read,
            output: &scratch.before_mixer,
        });
        (mixer, experts)
    }

    fn experts(&self) -> Option<&'a MoeWeights> {
        match &self.weights.feed_forward.as_ref()?.weights {
            FeedForwardWeights::Experts(weights) => Some(weights),
            FeedForwardWeights::Dense(_) => None,
        }
    }

    /// Runs the layer on what its [`Self::reads`] left, but for the last write
    /// to the streams, which it returns.
    pub fn decode<'s>(
        &self,
        graph: &mut CommandGraph,
        step: &Step,
        scratch: &'s LayerScratch,
    ) -> Result<WideWrite<'s>>
    where
        'a: 's,
    {
        let write = |weights, plus| WideWrite {
            weights,
            update: &scratch.update,
            plus,
        };
        let mixer = write(&self.weights.write, None);
        let Some(block) = &self.weights.feed_forward else {
            self.mixer(graph, step, scratch)?;
            return Ok(mixer);
        };
        let rows = step.rows();
        let read = WideRead {
            weights: &block.read,
            output: &scratch.normalized,
        };
        let through = |graph: &mut CommandGraph, network| {
            self.mixer(graph, step, scratch)?;
            let wide = scratch.wide(self.dims, rows);
            wide.write_read(graph, mixer, read, None);
            scratch.capture(graph, self.block + 1, [rows, self.dims.hidden]);
            self.feed_forward(graph, network, rows, scratch)
        };
        let routed = match &block.weights {
            FeedForwardWeights::Dense(weights) => {
                through(graph, weights)?;
                None
            }
            FeedForwardWeights::Experts(weights) => {
                // The routed experts read what was before the mixer, and only
                // the layer's last write takes what they leave. They begin
                // first of the two: 0.7 ms a step sooner than after the mixer.
                let mut chains = [CommandGraph::new(), CommandGraph::new()];
                self.route(&mut chains[0], weights, rows, scratch)?;
                through(&mut chains[1], &weights.shared)?;
                graph.side_by_side(chains);
                Some(&scratch.routed)
            }
        };
        Ok(write(&block.write, routed))
    }

    fn mixer(&self, graph: &mut CommandGraph, step: &Step, scratch: &LayerScratch) -> Result<()> {
        scratch.capture(graph, self.block, [step.rows(), self.dims.hidden]);
        match &self.weights.mixer {
            MixerWeights::Gdp(weights) => self.mix(graph, weights, step, scratch),
            MixerWeights::SparseAttention(weights) => self.attend(graph, weights, step, scratch),
        }
    }

    fn mix(
        &self,
        graph: &mut CommandGraph,
        weights: &GdpWeights,
        step: &Step,
        scratch: &LayerScratch,
    ) -> Result<()> {
        let rows = step.rows();
        let LayerScratch {
            normalized,
            packed,
            side,
            mixed,
            update,
            ..
        } = scratch;
        let kept = step.gdp.kept(self.index)?;
        let [packed, side] = kept
            .as_ref()
            .map_or([packed, side], <[Buffer; 2]>::each_ref);
        self.project_joint(graph, &weights.qkvg, [normalized, packed], rows, scratch)?;
        self.project(
            graph,
            &weights.beta_alpha,
            [normalized, side],
            rows,
            scratch,
        )?;
        gdp(
            graph,
            self.dims,
            weights,
            self.index,
            &step.gdp,
            [packed, side],
            mixed,
            &scratch.gdp,
        )?;
        self.project(graph, &weights.output, [mixed, update], rows, scratch)
    }

    fn attend(
        &self,
        graph: &mut CommandGraph,
        weights: &SparseAttentionWeights,
        step: &Step,
        scratch: &LayerScratch,
    ) -> Result<()> {
        let rows = step.rows();
        let LayerScratch {
            normalized,
            packed,
            side,
            mixed,
            update,
            ..
        } = scratch;
        self.project_joint(graph, &weights.qkv, [normalized, packed], rows, scratch)?;
        self.project(
            graph,
            &weights.indexer_key,
            [normalized, side],
            rows,
            scratch,
        )?;
        let layer = (&step.kv, self.index);
        store_keys(graph, self.dims, weights, layer, [packed, side]);
        if selects(self.dims, &step.kv) {
            self.select(graph, weights, step, scratch)?;
        }
        attend_keys(graph, self.dims, layer, [packed, mixed], &scratch.attention)?;
        self.project(graph, &weights.output, [mixed, update], rows, scratch)
    }

    /// Selects the keys of a step that sees more than a row attends to.
    fn select(
        &self,
        graph: &mut CommandGraph,
        weights: &SparseAttentionWeights,
        step: &Step,
        scratch: &LayerScratch,
    ) -> Result<()> {
        let rows = step.rows();
        let LayerScratch {
            normalized,
            indexer_input,
            indexer_queries: queries,
            indexer_weights: head_weights,
            ..
        } = scratch;
        let norm = &weights.indexer_query_norm;
        let normed = [normalized, indexer_input];
        layer_norm_rows(graph, norm, self.dims.layer_norm_epsilon, normed, rows);
        let indexer = &weights.indexer_query;
        self.project(graph, indexer, [indexer_input, queries], rows, scratch)?;
        let target = Target {
            buffer: head_weights,
            dtype: TensorType::F32,
            columns: INDEXER_WEIGHTS,
        };
        float_projection(graph, &weights.indexer_weights, normalized, target, rows)?;
        let layer = (&step.kv, self.index);
        let read = [queries, head_weights];
        select_keys(graph, self.dims, layer, read, &scratch.attention)
    }

    /// The routed experts, on what the streams held before the mixer.
    fn route(
        &self,
        graph: &mut CommandGraph,
        weights: &MoeWeights,
        rows: u32,
        scratch: &LayerScratch,
    ) -> Result<()> {
        let LayerScratch {
            before_mixer,
            latent,
            latent_output,
            routed,
            ..
        } = scratch;
        let moe = LatentMoe {
            dims: self.dims,
            weights,
            rows,
            scratch: &scratch.moe,
        };
        let project = |graph: &mut CommandGraph, planes, rows_of| {
            self.project_with(graph, &[planes], rows_of, rows, &scratch.routed_linear)
        };
        moe.route(graph, before_mixer)?;
        project(graph, &weights.latent_down, [before_mixer, latent])?;
        moe.experts(graph, latent);
        moe.combine(graph, latent_output);
        project(graph, &weights.latent_up, [latent_output, routed])
    }

    /// A dense network, or the shared expert.
    fn feed_forward(
        &self,
        graph: &mut CommandGraph,
        weights: &DenseWeights,
        rows: u32,
        scratch: &LayerScratch,
    ) -> Result<()> {
        let LayerScratch {
            normalized,
            inner,
            update,
            ..
        } = scratch;
        self.project(graph, &weights.up, [normalized, inner], rows, scratch)?;
        clamped_square(graph, inner, rows * weights.up.rows);
        self.project(graph, &weights.down, [inner, update], rows, scratch)
    }

    fn project(
        &self,
        graph: &mut CommandGraph,
        planes: &Planes,
        rows_of: [&Buffer; 2],
        rows: u32,
        scratch: &LayerScratch,
    ) -> Result<()> {
        self.project_with(graph, &[planes], rows_of, rows, &scratch.linear)
    }

    fn project_joint(
        &self,
        graph: &mut CommandGraph,
        segments: &[Planes],
        rows_of: [&Buffer; 2],
        rows: u32,
        scratch: &LayerScratch,
    ) -> Result<()> {
        let segments: Vec<_> = segments.iter().collect();
        self.project_with(graph, &segments, rows_of, rows, &scratch.linear)
    }

    fn project_with(
        &self,
        graph: &mut CommandGraph,
        segments: &[&Planes],
        [input, output]: [&Buffer; 2],
        rows: u32,
        scratch: &LinearScratch,
    ) -> Result<()> {
        let target = Target::bf16(output, segments.iter().map(|s| s.rows).sum());
        let input = Input::Rows(input);
        self.linear
            .project(graph, segments, input, target, rows, scratch)
    }

    /// The segments of the mixer's wide projection.
    fn joint(&self) -> &'a [Planes] {
        match &self.weights.mixer {
            MixerWeights::Gdp(w) => &w.qkvg,
            MixerWeights::SparseAttention(w) => &w.qkv,
        }
    }

    /// The mixer's small projection, its output and, of an attention, the
    /// indexer's.
    fn mixer_planes(&self) -> Vec<&'a Planes> {
        match &self.weights.mixer {
            MixerWeights::Gdp(w) => vec![&w.beta_alpha, &w.output],
            MixerWeights::SparseAttention(w) => {
                vec![&w.indexer_key, &w.output, &w.indexer_query]
            }
        }
    }

    /// Every projection but the [`Self::joint`] one and those of the routed
    /// experts.
    fn planes(&self) -> Vec<&'a Planes> {
        let mut planes = self.mixer_planes();
        match self
            .weights
            .feed_forward
            .as_ref()
            .map(|block| &block.weights)
        {
            Some(FeedForwardWeights::Dense(w)) => planes.extend([&w.up, &w.down]),
            Some(FeedForwardWeights::Experts(w)) => {
                planes.extend([&w.shared.up, &w.shared.down]);
            }
            None => {}
        }
        planes
    }
}
