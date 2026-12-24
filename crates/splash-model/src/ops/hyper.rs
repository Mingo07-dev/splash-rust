//! Hyper-connections: a layer reads a gated mix of the residual streams and
//! adds its branch to each stream by an injection weight.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/HyperConnection.cpp (Apache-2.0; see NOTICE). Changes: only a
//! hidden width of 2048; the low-rank projections between the dispatches are
//! the caller's.

use splash_metal::{Buffer, CommandGraph, Device, PipelineKey, Size3, Storage};

use super::{GROUP_THREADS, LinearScratch, dispatch};
use crate::{ModelError, Result};

/// The hidden width the norm kernels are built for.
const HIDDEN: u32 = 2048;
/// Residual streams the kernels take.
const STREAMS: u32 = 4;
/// The most rows normalized with a threadgroup for each stream; the kernel for
/// more (a prompt's) sums the injection logits in another order.
const STREAM_ROWS: u32 = 64;

/// `HyperConnectionParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ConnectionParams {
    rows: u32,
    hidden: u32,
    streams: u32,
    rank: u32,
    inject: u32,
}

/// `HyperStreamMeanParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct StreamMeanParams {
    rows: u32,
    hidden: u32,
    streams: u32,
    row: u32,
    stride: u32,
    column: u32,
}

/// What the norm's threadgroups sum the injection logits in. The kernels leave
/// it as they find it: zero.
#[derive(Clone, Debug)]
pub struct HyperScratch {
    rows: u32,
    partials: Buffer,
    counters: Buffer,
}

impl HyperScratch {
    /// Scratch for mixes of up to `rows` rows.
    pub fn new(device: &Device, rows: u32) -> Result<Self> {
        let summed = rows.min(STREAM_ROWS);
        let partials = (summed * STREAMS * STREAMS) as usize * size_of::<f32>();
        let counters = summed as usize * size_of::<u32>();
        Ok(Self {
            rows,
            partials: device.buffer(partials, Storage::Shared)?,
            counters: device.buffer(counters, Storage::Shared)?,
        })
    }
}

/// The buffers of one normalization of the streams.
pub struct HyperMix<'a> {
    /// `rows` x (streams x hidden) f32.
    pub streams: &'a Buffer,
    pub norm: &'a Buffer,
    /// The normalized streams, bf16.
    pub normalized: &'a Buffer,
    /// The injection matrix, for a mix whose branch is added back.
    pub inject: Option<&'a Buffer>,
    /// An f32 weight for each row and stream: the last branch's are read, then
    /// the next one's are written over them.
    pub weights: Option<&'a Buffer>,
    /// The last branch (bf16), added to the streams first.
    pub branch: Option<&'a Buffer>,
}

/// The dispatches of one model's hyper-connections.
#[derive(Clone, Copy, Debug)]
pub struct HyperOps {
    pub rank: u32,
    /// GPU cores.
    pub cores: u32,
}

impl HyperOps {
    /// Copies bf16 `embedding` rows into every f32 stream.
    pub fn init(&self, graph: &mut CommandGraph, embedding: &Buffer, streams: &Buffer, rows: u32) {
        let buffers = vec![embedding.clone(), streams.clone()];
        self.per_value(graph, "hyper_connection_init", buffers, rows);
    }

    /// Normalizes the streams, after adding the last branch where given, and
    /// computes the next branch's weights where the mix injects.
    pub fn normalize(
        &self,
        graph: &mut CommandGraph,
        mix: &HyperMix<'_>,
        scratch: &HyperScratch,
        rows: u32,
    ) -> Result<()> {
        if rows > scratch.rows {
            return Err(ModelError::Unsupported(format!("a mix of {rows} rows")));
        }
        if mix.weights.is_none() && (mix.branch.is_some() || mix.inject.is_some()) {
            return Err(ModelError::Unsupported(
                "a mix without its branch weights".into(),
            ));
        }
        let combine = if mix.branch.is_some() { "combine_" } else { "" };
        // The kernel reads nothing from the arguments a mix lacks.
        let unused = mix.norm;
        let mut buffers = [
            mix.streams,
            mix.norm,
            mix.inject.unwrap_or(unused),
            mix.normalized,
            mix.weights.unwrap_or(unused),
            mix.branch.unwrap_or(unused),
        ]
        .map(Buffer::clone)
        .to_vec();
        let (shape, groups) = if rows > STREAM_ROWS {
            ("loaded".to_owned(), Size3::linear(rows))
        } else {
            let (partials, counters) = match mix.inject {
                Some(_) => (&scratch.partials, &scratch.counters),
                None => (unused, unused),
            };
            buffers.extend([partials.clone(), counters.clone()]);
            // One row a group while that leaves no more than four groups a core.
            let group_rows = if rows * STREAMS <= 4 * self.cores {
                1
            } else {
                2
            };
            let groups = Size3::new(STREAMS, rows.div_ceil(group_rows), 1);
            (format!("streams{group_rows}"), groups)
        };
        graph.push(dispatch(
            PipelineKey::new(format!("hyper_connection_{combine}norm_{shape}_{HIDDEN}")),
            buffers,
            &self.params(rows, mix.inject.is_some()),
            groups,
            GROUP_THREADS,
        ));
        Ok(())
    }

    /// Activates the down projection's bf16 output: in place, or only into
    /// the up projection's `table` where that reads one.
    pub fn low(
        &self,
        graph: &mut CommandGraph,
        low: &Buffer,
        table: Option<&LinearScratch>,
        rows: u32,
    ) {
        let mut buffers = vec![low.clone()];
        let (name, groups) = if let Some(scratch) = table {
            buffers.extend(scratch.table().map(Buffer::clone));
            ("hyper_connection_low_table16f", rows)
        } else {
            let groups = (rows * self.rank).div_ceil(GROUP_THREADS);
            ("hyper_connection_low", groups)
        };
        graph.push(dispatch(
            PipelineKey::new(name),
            buffers,
            &self.params(rows, false),
            Size3::linear(groups),
            GROUP_THREADS,
        ));
    }

    /// The branch's bf16 input: the normalized streams' mean by their gates.
    /// Also fills the `table` of the projection that reads it first, if any.
    pub fn mix(
        &self,
        graph: &mut CommandGraph,
        normalized: &Buffer,
        gate: &Buffer,
        mixed: &Buffer,
        table: Option<&LinearScratch>,
        rows: u32,
    ) {
        let mut buffers = vec![normalized.clone(), gate.clone(), mixed.clone()];
        let name = if let Some(scratch) = table {
            buffers.extend(scratch.table().map(Buffer::clone));
            "hyper_connection_mix_table16f"
        } else {
            "hyper_connection_mix"
        };
        self.per_value(graph, name, buffers, rows);
    }

    /// Adds the bf16 `branch` to every stream by its weight.
    pub fn combine(
        &self,
        graph: &mut CommandGraph,
        streams: &Buffer,
        branch: &Buffer,
        weights: &Buffer,
        rows: u32,
    ) {
        let buffers = vec![streams.clone(), branch.clone(), weights.clone()];
        self.per_value(graph, "hyper_connection_combine", buffers, rows);
    }

    /// The mean of the streams of `rows` rows from the first, bf16.
    pub fn stream_mean(
        &self,
        graph: &mut CommandGraph,
        streams: &Buffer,
        destination: &Buffer,
        rows: u32,
    ) {
        graph.push(dispatch(
            PipelineKey::new("hyper_connection_stream_mean"),
            vec![streams.clone(), destination.clone()],
            &StreamMeanParams {
                rows,
                hidden: HIDDEN,
                streams: STREAMS,
                row: 0,
                stride: HIDDEN,
                column: 0,
            },
            Size3::new(rows, HIDDEN / GROUP_THREADS, 1),
            GROUP_THREADS,
        ));
    }

    /// A kernel with a thread for each hidden value of a row.
    fn per_value(&self, graph: &mut CommandGraph, name: &str, buffers: Vec<Buffer>, rows: u32) {
        graph.push(dispatch(
            PipelineKey::new(name),
            buffers,
            &self.params(rows, false),
            Size3::new(rows, HIDDEN / GROUP_THREADS, 1),
            GROUP_THREADS,
        ));
    }

    fn params(&self, rows: u32, inject: bool) -> ConnectionParams {
        ConnectionParams {
            rows,
            hidden: HIDDEN,
            streams: STREAMS,
            rank: self.rank,
            inject: u32::from(inject),
        }
    }
}
