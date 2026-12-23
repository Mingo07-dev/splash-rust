//! The rows of a decode step: each lane's block of them.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/metal/abi/VerifyTree.h (Apache-2.0; see NOTICE). Changes: only chains.

use splash_metal::{Buffer, Device};

use super::{LaneRows, MAX_LANES};
use crate::{ModelError, Result};

/// The most rows of one lane's block (`SPLASH_TARGET_VERIFY_ROWS`).
pub const MAX_BLOCK_ROWS: u32 = 16;
/// The parent of a block's first row.
const NO_PARENT: u32 = 0xFFFF;

/// The blocks of a step's lanes, one after another, each row following the one
/// before it.
#[derive(Clone, Debug)]
pub struct Block {
    lanes: Vec<LaneRows>,
    /// `SplashLaneRows` a lane.
    pub(super) lane_rows: Buffer,
    /// `SplashTreeRow` a row.
    pub(super) tree: Buffer,
}

impl Block {
    /// Lanes of `rows` rows each.
    pub fn chains(device: &Device, rows: &[u32]) -> Result<Self> {
        let fits = (1..=MAX_LANES).contains(&rows.len())
            && rows.iter().all(|r| (1..=MAX_BLOCK_ROWS).contains(r));
        if !fits {
            return Err(ModelError::Unsupported(format!("blocks of {rows:?} rows")));
        }
        let mut first = 0;
        let lanes: Vec<_> = rows
            .iter()
            .map(|&rows| {
                let lane = LaneRows { first, rows };
                first += rows;
                lane
            })
            .collect();
        let lane_rows: Vec<u32> = lanes.iter().flat_map(|l| [l.first, l.rows]).collect();
        let tree: Vec<u32> = rows
            .iter()
            .flat_map(|&r| 0..r)
            .flat_map(chain_row)
            .collect();
        Ok(Self {
            lanes,
            lane_rows: device.buffer_with(&lane_rows)?,
            tree: device.buffer_with(&tree)?,
        })
    }

    pub fn lanes(&self) -> &[LaneRows] {
        &self.lanes
    }

    /// Rows of all lanes.
    pub fn rows(&self) -> u32 {
        self.lanes.iter().map(|l| l.rows).sum()
    }

    /// Rows of the largest lane.
    pub fn most_rows(&self) -> u32 {
        self.lanes.iter().map(|l| l.rows).max().unwrap_or(0)
    }
}

/// A `SplashTreeRow` as two words: the path to the row, itself included, then
/// its parent and depth of 16 bits each.
fn chain_row(row: u32) -> [u32; 2] {
    let parent = row.checked_sub(1).unwrap_or(NO_PARENT);
    [(2 << row) - 1, parent | row << 16]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chains_row_follows_all_before_it() {
        assert_eq!(chain_row(0), [0b1, 0xFFFF]);
        assert_eq!(chain_row(3), [0b1111, 3 << 16 | 2]);
        assert_eq!(chain_row(15), [0xFFFF, 15 << 16 | 14]);
    }
}
