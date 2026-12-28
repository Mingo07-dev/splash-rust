//! One layer: the gated attention, then the gated MLP, each between a norm of
//! the fp32 stream and one of what it adds to the stream.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/model/MuseGlimmerTarget.cpp and QwenTarget.cpp (Apache-2.0; see
//! NOTICE). Changes: a prompt's last layer computes all its rows; the gate and
//! the up projection are two dispatches.

use splash_metal::{Buffer, CommandGraph, Device};

use super::Dimensions;
use super::kv::KvStep;
use super::weights::LayerWeights;
use crate::Result;
use crate::ops::{
    DENSE_ATTENTION_PACKED, DenseAttentionScratch, DenseAttentionSize, Input, LinearOps,
    LinearScratch, ProjectionInput, StreamRows, Target, add_residual, add_residual_and_norm,
    dense_attention, norm_stream,
};
use crate::planes::{Floats, Planes};
use crate::scratch::{Rows, linear_scratch, overlaid};
use crate::selection::COLUMN_ROWS;

/// The fewest rows that the gate and the up projection take: the tile of fewer
/// takes no gates.
const GATED_ROWS: u32 = COLUMN_ROWS + 1;

/// Weights that take the same rows, on the tiles of a mode.
pub(super) struct Projection<'a> {
    pub linear: LinearOps,
    pub segments: Vec<&'a Planes>,
    /// A step of fewer rows goes as one of so many, in the same lane of eight.
    least_rows: u32,
}

impl<'a> Projection<'a> {
    pub fn new(linear: LinearOps, segments: Vec<&'a Planes>) -> Self {
        Self {
            linear,
            segments,
            least_rows: 1,
        }
    }

    /// Where the kernel before it leaves its `rows` rows: in the scratch's table
    /// too, if that is what the projection reads.
    fn input<'s>(
        &self,
        buffer: &'s Buffer,
        rows: u32,
        scratch: &'s LinearScratch,
    ) -> Result<ProjectionInput<'s>> {
        let rows = rows.max(self.least_rows);
        let tabulated = self.linear.takes_table(&self.segments, rows)?;
        Ok(ProjectionInput {
            rows: buffer,
            table: tabulated.then(|| scratch.table()),
        })
    }

    pub fn decode(
        &self,
        graph: &mut CommandGraph,
        input: ProjectionInput<'_>,
        gates: Option<&Buffer>,
        target: Target<'_>,
        rows: u32,
        scratch: &LinearScratch,
    ) -> Result<()> {
        let input = Input::tabulated_or(input.table.is_some(), input.rows);
        let (segments, rows) = (&self.segments, rows.max(self.least_rows));
        self.linear
            .project_gated(graph, segments, input, gates, target, rows, scratch)
    }
}

/// A norm of the stream, and the projection that takes its rows.
pub(super) struct Reader<'a> {
    pub norm: &'a Floats,
    pub projection: Projection<'a>,
}

impl Reader<'_> {
    /// Normalizes the stream for the projection.
    pub fn normalize<'s>(
        &self,
        graph: &mut CommandGraph,
        stream: StreamRows<'_>,
        scratch: &'s LayerScratch,
    ) -> Result<ProjectionInput<'s>> {
        let input = self.input(stream.rows, scratch)?;
        norm_stream(graph, stream, &self.norm.buffer, input);
        Ok(input)
    }

    /// What the norm leaves of `rows` rows.
    pub fn input<'s>(&self, rows: u32, scratch: &'s LayerScratch) -> Result<ProjectionInput<'s>> {
        self.projection
            .input(&scratch.normalized, rows, &scratch.linear)
    }
}

/// What the layers of a command graph share.
#[derive(Clone, Debug)]
pub(super) struct LayerScratch {
    /// The fp32 stream.
    pub stream: Buffer,
    /// The stream as the next projection takes it. This and the rest are bf16.
    normalized: Buffer,
    /// The attention's queries, gates, keys and values, and what it reads: with
    /// the attention's own scratch over the memory of the MLP's two.
    packed: Buffer,
    read: Buffer,
    /// The MLP's gates, and the up projection's rows by them.
    gates: Buffer,
    gated: Buffer,
    /// What a sublayer adds to the stream, before its norm.
    sublayer: Buffer,
    attention: DenseAttentionScratch,
    pub linear: LinearScratch,
}

impl LayerScratch {
    /// For the `layers` and the `head` after them, of up to `lanes` lanes of up
    /// to `tokens` tokens, and `rows` rows in all.
    pub fn new(
        device: &Device,
        layers: &[Layer<'_>],
        head: (Projection<'_>, u32),
        lanes: usize,
        rows: u32,
        tokens: u32,
    ) -> Result<Self> {
        let dims = layers[0].dims;
        let projections = layers.iter().flat_map(Layer::projections).chain([head]);
        let projections = projections.map(|(p, columns)| (p.linear, p.segments, columns));
        let held = Rows { device, rows };
        let size = DenseAttentionSize::new(lanes, rows, tokens);
        let [queries, partials, statistics] = size.bytes();
        // The MLP starts once all that the attention leaves is in the stream.
        let ([packed, read, attention @ ..], [gates, gated]) = overlaid(
            device,
            (
                [
                    held.bf16_bytes(DENSE_ATTENTION_PACKED),
                    held.bf16_bytes(dims.attention_width()),
                    queries,
                    partials,
                    statistics,
                ],
                [held.bf16_bytes(dims.mlp); 2],
            ),
        )?;
        Ok(Self {
            stream: held.f32(dims.hidden)?,
            normalized: held.bf16(dims.hidden)?,
            packed,
            read,
            gates,
            gated,
            sublayer: held.bf16(dims.hidden)?,
            attention: DenseAttentionScratch::over(size, attention),
            linear: linear_scratch(device, projections, rows.max(GATED_ROWS))?,
        })
    }

    /// The stream of a step's rows.
    pub fn stream(&self, dims: &Dimensions, rows: u32) -> StreamRows<'_> {
        StreamRows {
            buffer: &self.stream,
            width: dims.hidden,
            rows,
        }
    }
}

pub(super) struct Layer<'a> {
    pub dims: &'a Dimensions,
    pub weights: &'a LayerWeights,
    pub index: u32,
    pub linear: LinearOps,
}

impl<'a> Layer<'a> {
    /// What reads the stream before the layer.
    pub fn reader(&self) -> Reader<'a> {
        let weights = &self.weights.attention;
        Reader {
            norm: &self.weights.attention_norm,
            projection: self.project([&weights.query_gate, &weights.key, &weights.value]),
        }
    }

    /// Runs the layer on rows that its [`Self::reader`] left, and leaves the
    /// `next` one's, if there is any.
    pub fn decode(
        &self,
        graph: &mut CommandGraph,
        step: &KvStep,
        next: Option<&Reader<'_>>,
        scratch: &LayerScratch,
    ) -> Result<()> {
        let rows = step.block.rows();
        self.attend(graph, step, scratch)?;
        let mlp = self.mlp_reader();
        let post = &self.weights.attention_post_norm;
        self.add_sublayer(graph, post, Some(&mlp), rows, scratch)?;
        self.feed_forward(graph, &mlp, rows, scratch)?;
        self.add_sublayer(graph, &self.weights.mlp_post_norm, next, rows, scratch)
    }

    fn attend(
        &self,
        graph: &mut CommandGraph,
        step: &KvStep,
        scratch: &LayerScratch,
    ) -> Result<()> {
        let rows = step.block.rows();
        let LayerScratch {
            packed,
            read,
            sublayer,
            linear,
            ..
        } = scratch;
        let reader = self.reader();
        let target = Target::bf16(packed, DENSE_ATTENTION_PACKED);
        let input = reader.input(rows, scratch)?;
        reader
            .projection
            .decode(graph, input, None, target, rows, linear)?;
        let weights = &self.weights.attention;
        let norms = [&weights.query_norm.buffer, &weights.key_norm.buffer];
        let output = self.project([&weights.output]);
        let hidden = output.input(read, rows, linear)?;
        let attention = &scratch.attention;
        dense_attention(graph, step, self.index, norms, packed, hidden, attention)?;
        let target = Target::bf16(sublayer, self.dims.hidden);
        output.decode(graph, hidden, None, target, rows, linear)
    }

    /// The MLP on the rows that its reader `mlp` left.
    fn feed_forward(
        &self,
        graph: &mut CommandGraph,
        mlp: &Reader<'_>,
        rows: u32,
        scratch: &LayerScratch,
    ) -> Result<()> {
        let LayerScratch {
            gates,
            gated,
            sublayer,
            linear,
            ..
        } = scratch;
        let target = |buffer| Target::bf16(buffer, self.dims.mlp);
        let input = mlp.input(rows, scratch)?;
        mlp.projection
            .decode(graph, input, None, target(gates), rows, linear)?;
        self.up()
            .decode(graph, input, Some(gates), target(gated), rows, linear)?;
        let input = ProjectionInput {
            rows: gated,
            table: None,
        };
        let target = Target::bf16(sublayer, self.dims.hidden);
        self.project([&self.weights.mlp.down])
            .decode(graph, input, None, target, rows, linear)
    }

    /// Adds a sublayer's rows by their norm `post`, and leaves the sums as the
    /// `next` projection takes them.
    fn add_sublayer(
        &self,
        graph: &mut CommandGraph,
        post: &Floats,
        next: Option<&Reader<'_>>,
        rows: u32,
        scratch: &LayerScratch,
    ) -> Result<()> {
        let stream = scratch.stream(self.dims, rows);
        let (sublayer, post) = (&scratch.sublayer, &post.buffer);
        match next {
            Some(next) => {
                let norms = [post, &next.norm.buffer];
                let input = next.input(rows, scratch)?;
                add_residual_and_norm(graph, stream, sublayer, norms, input);
            }
            None => add_residual(graph, stream, sublayer, post),
        }
        Ok(())
    }

    /// What reads the stream between the attention and the MLP.
    fn mlp_reader(&self) -> Reader<'a> {
        Reader {
            norm: &self.weights.mlp_norm,
            projection: self.gated([&self.weights.mlp.gate]),
        }
    }

    fn up(&self) -> Projection<'a> {
        self.gated([&self.weights.mlp.up])
    }

    fn project<const N: usize>(&self, segments: [&'a Planes; N]) -> Projection<'a> {
        Projection::new(self.linear, segments.to_vec())
    }

    fn gated<const N: usize>(&self, segments: [&'a Planes; N]) -> Projection<'a> {
        Projection {
            least_rows: GATED_ROWS,
            ..self.project(segments)
        }
    }

    /// Every projection, and the columns of its target.
    fn projections(&self) -> [(Projection<'a>, u32); 5] {
        let weights = self.weights;
        let Dimensions { hidden, mlp, .. } = *self.dims;
        [
            (self.reader().projection, DENSE_ATTENTION_PACKED),
            (self.project([&weights.attention.output]), hidden),
            (self.mlp_reader().projection, mlp),
            (self.up(), mlp),
            (self.project([&weights.mlp.down]), hidden),
        ]
    }
}
