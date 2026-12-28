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
        self.shared(self.bf16_bytes(columns))
    }

    pub fn f32(self, columns: u32) -> Result<Buffer> {
        self.shared(self.bytes(columns, size_of::<f32>()))
    }

    /// The length of [`Self::bf16`].
    pub fn bf16_bytes(self, columns: u32) -> usize {
        self.bytes(columns, size_of::<u16>())
    }

    fn bytes(self, columns: u32, value: usize) -> usize {
        self.rows.next_multiple_of(LANE_ROWS) as usize * columns as usize * value
    }

    fn shared(self, bytes: usize) -> Result<Buffer> {
        Ok(self.device.buffer(bytes, Storage::Shared)?)
    }
}

/// Alignment of the buffers in one allocation.
const SECTION: usize = 16 * 1024;

/// Two groups of buffers of these `lengths` over the same memory, those of a
/// group one after another: what is in one is lost once the other is written.
pub(crate) fn overlaid<const A: usize, const B: usize>(
    device: &Device,
    lengths: ([usize; A], [usize; B]),
) -> Result<([Buffer; A], [Buffer; B])> {
    let (one, other) = lengths;
    let bytes = |group: &[usize]| group.iter().map(|b| b.next_multiple_of(SECTION)).sum();
    let bytes = usize::max(bytes(&one), bytes(&other));
    let memory = device.buffer(bytes, Storage::Private)?;
    Ok((in_turn(&memory, one)?, in_turn(&memory, other)?))
}

/// Views of `memory` of these `lengths`, one after another.
fn in_turn<const N: usize>(memory: &Buffer, lengths: [usize; N]) -> Result<[Buffer; N]> {
    let mut at = 0;
    let views = lengths.map(|bytes| {
        let view = memory.view(at, bytes);
        at += bytes.next_multiple_of(SECTION);
        view
    });
    let views = views
        .into_iter()
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(views.try_into().expect("a view for each length"))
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

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests {
    use super::*;

    #[test]
    fn groups_overlay_each_other_and_their_own_buffers_do_not() {
        let device = Device::new().unwrap();
        let ([a, b], [c]) = overlaid(&device, ([SECTION + 1, 10], [SECTION])).unwrap();
        assert_eq!([&a, &b, &c].map(Buffer::len), [SECTION + 1, 10, SECTION]);
        assert_eq!([&a, &b, &c].map(Buffer::offset), [0, 2 * SECTION, 0]);
        assert!(a.same_allocation(&b) && a.same_allocation(&c));
        assert_eq!(a.allocated_size(), 3 * SECTION);
    }
}
