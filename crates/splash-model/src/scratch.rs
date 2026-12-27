//! Buffers for the rows of a step, whatever the family of its layers.

use splash_metal::{Buffer, Device, Storage};

use crate::ops::{LinearOps, LinearScratch, ScratchSize};
use crate::planes::Planes;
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

/// Refuses `what`, a step of `rows` rows, where its scratch holds fewer.
pub(crate) fn over_scratch(what: &str, rows: u32, held: u32) -> Result<()> {
    if rows > held {
        let step = format!("{what} of {rows} rows over its scratch's {held}");
        return Err(ModelError::Unsupported(step));
    }
    Ok(())
}
