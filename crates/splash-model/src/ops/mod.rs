//! Kernel dispatches of the graph's operations: each function appends to a
//! command graph, whose dispatches see the writes of those before them.

mod block;
mod embedding;
mod gdn;
mod hyper;
mod linear;
mod normalization;
mod rope;
mod sampling;

pub use block::{Block, MAX_BLOCK_ROWS};
pub use embedding::embed_iq4_nl;
pub use gdn::{PACKED_STRIDE, gdn_decode};
pub use hyper::{HyperMix, HyperOps, HyperScratch};
pub use linear::{Input, LinearOps, LinearScratch, ScratchSize, Target, float_projection};
pub use normalization::rms_norm;
pub use rope::{TARGET_PAIRS, target_rope_tables};
pub use sampling::{ArgmaxScratch, LaneRows, MAX_LANES, argmax};

use splash_metal::{Buffer, Dispatch, Grid, PipelineKey, Size3};

/// Threads of the kernels' usual threadgroup.
const GROUP_THREADS: u32 = 256;

/// A dispatch of `groups` threadgroups of `threads` threads.
fn dispatch<P: Copy>(
    pipeline: PipelineKey,
    buffers: Vec<Buffer>,
    params: &P,
    groups: Size3,
    threads: u32,
) -> Dispatch {
    Dispatch {
        pipeline,
        buffers,
        params: Some(Dispatch::params_bytes(params)),
        grid: Grid::Threadgroups(groups),
        threads_per_group: Size3::linear(threads),
    }
}
