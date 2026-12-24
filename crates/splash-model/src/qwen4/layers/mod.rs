//! The layers' mixers, their MoE block, the mixes ahead of both and the n-gram
//! embedding of one layer.

mod attention;
mod gdn;
mod hyper;
mod moe;
mod ple;

pub use attention::{AttentionLayer, AttentionLayerScratch};
pub use gdn::{GdnLayer, GdnScratch};
pub use hyper::{MixLayer, MixScratch, Residual};
pub use moe::MoeLayer;
pub use ple::{PleLayer, PleScratch};

use splash_metal::{Buffer, Device, Storage};

use super::weights::Planes;
use crate::ops::{LinearOps, LinearScratch, ScratchSize};
use crate::selection::{DECODE_ROWS, LANE_ROWS, PREFILL_ROWS};
use crate::{ModelError, Result};

/// Buffers of whole lanes for `rows` rows, shared so that tests can read them.
#[derive(Clone, Copy)]
pub(crate) struct Rows<'a> {
    pub device: &'a Device,
    pub rows: u32,
}

impl Rows<'_> {
    pub fn bf16(self, columns: u32) -> Result<Buffer> {
        self.values(columns, size_of::<u16>())
    }

    pub fn f32(self, columns: u32) -> Result<Buffer> {
        self.values(columns, size_of::<f32>())
    }

    fn values(self, columns: u32, bytes: usize) -> Result<Buffer> {
        let rows = self.rows.next_multiple_of(LANE_ROWS) as usize;
        let bytes = rows * columns as usize * bytes;
        Ok(self.device.buffer(bytes, Storage::Shared)?)
    }
}

/// What any of the projections needs for up to `rows` rows: each its segments
/// and the columns from one target row to the next.
pub(crate) fn linear_scratch<'a>(
    device: &Device,
    projections: impl Iterator<Item = (LinearOps, Vec<&'a Planes>, u32)>,
    rows: u32,
) -> Result<LinearScratch> {
    let mut size = ScratchSize::default();
    for (linear, segments, columns) in projections {
        // Past the decode tiles the need grows with the tiles, but their splits
        // shrink: every whole number of tiles counts.
        let decode = 1..=rows.min(DECODE_ROWS + 1);
        let tiles = (PREFILL_ROWS..=rows).step_by(PREFILL_ROWS as usize);
        for rows in decode.chain(tiles).chain([rows]) {
            size = size.max(linear.scratch_size(&segments, columns, rows)?);
        }
    }
    LinearScratch::new(device, size)
}

/// The bf16 rows a mixer reads.
#[derive(Clone, Copy, Debug)]
pub struct MixerInput<'a> {
    pub rows: &'a Buffer,
    /// Whether the table of the mixer's scratch holds them already, for the
    /// projection that reads them first ([`GdnLayer::input_table`],
    /// [`AttentionLayer::input_table`]).
    pub tabulated: bool,
}

impl<'a> From<&'a Buffer> for MixerInput<'a> {
    fn from(rows: &'a Buffer) -> Self {
        Self {
            rows,
            tabulated: false,
        }
    }
}

fn over_scratch(what: &str, rows: u32, held: u32) -> Result<()> {
    if rows > held {
        let step = format!("{what} of {rows} rows over its scratch's {held}");
        return Err(ModelError::Unsupported(step));
    }
    Ok(())
}
