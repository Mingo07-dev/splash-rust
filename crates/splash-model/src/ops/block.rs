//! The rows of a step: each lane's block of them, or a part of one's prompt.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/metal/abi/VerifyTree.h (Apache-2.0; see NOTICE). Changes: only chains
//! and prompts.

use splash_metal::{Buffer, Device};

use super::{LaneRows, MAX_LANES};
use crate::{ModelError, Result};

/// The most rows of one lane's block (`SPLASH_TARGET_VERIFY_ROWS`).
pub const MAX_BLOCK_ROWS: u32 = 16;
/// The most rows of a prompt's step (`SPLASH_PREFILL_TOKEN_BUDGET`): the
/// attention kernels skip a longer one without an error.
pub const MAX_PROMPT_ROWS: u32 = 2048;
/// The parent of a block's first row.
const NO_PARENT: u32 = 0xFFFF;

/// Rows that the attention reads together: a lane's, or one of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Sequence {
    /// The lane, and its rows before these.
    pub lane: usize,
    pub skipped: u32,
    pub rows: u32,
}

/// The blocks of a step's lanes, one after another, each row following the one
/// before it. A prompt's rows are all kept, so they are no tree to choose from
/// and may be any number.
#[derive(Clone, Debug)]
pub struct Block {
    lanes: Vec<LaneRows>,
    /// `SplashLaneRows` a lane.
    pub(super) lane_rows: Buffer,
    /// What the attention reads, in the rows' order: [`MAX_LANES`] at most.
    pub(super) sequences: Vec<Sequence>,
    /// `SplashLaneRows` a sequence.
    pub(super) sequence_rows: Buffer,
    /// Whether a sequence's rows see one another by the tree, or by their
    /// positions.
    pub(super) by_tree: bool,
    /// `SplashTreeRow` a row; of a prompt, which has none, any buffer.
    pub(super) tree: Buffer,
    prompt: bool,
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
        let lane_rows = device.buffer_with(&lane_rows)?;
        let tree: Vec<u32> = rows
            .iter()
            .flat_map(|&r| 0..r)
            .flat_map(chain_row)
            .collect();
        Ok(Self {
            sequences: whole(&lanes),
            lanes,
            sequence_rows: lane_rows.clone(),
            lane_rows,
            tree: device.buffer_with(&tree)?,
            by_tree: true,
            prompt: false,
        })
    }

    /// The same, with the attention reading each row as in a step of its own:
    /// up to [`MAX_LANES`] rows in all.
    pub fn rows_apart(device: &Device, rows: &[u32]) -> Result<Self> {
        let mut block = Self::chains(device, rows)?;
        let all = block.rows();
        if all as usize > MAX_LANES {
            return Err(ModelError::Unsupported(format!("{all} rows apart")));
        }
        block.sequences = apart(&block.lanes);
        let sequence_rows: Vec<u32> = (0..all).flat_map(|row| [row, 1]).collect();
        block.sequence_rows = device.buffer_with(&sequence_rows)?;
        block.by_tree = false;
        Ok(block)
    }

    /// One lane's next `rows` rows of a prompt.
    pub fn prompt(device: &Device, rows: u32) -> Result<Self> {
        if !(1..=MAX_PROMPT_ROWS).contains(&rows) {
            return Err(ModelError::Unsupported(format!("a prompt of {rows} rows")));
        }
        let lane_rows = device.buffer_with(&[0, rows])?;
        let lanes = vec![LaneRows { first: 0, rows }];
        Ok(Self {
            sequences: whole(&lanes),
            lanes,
            sequence_rows: lane_rows.clone(),
            tree: lane_rows.clone(),
            lane_rows,
            by_tree: false,
            prompt: true,
        })
    }

    pub fn is_prompt(&self) -> bool {
        self.prompt
    }

    pub fn lanes(&self) -> &[LaneRows] {
        &self.lanes
    }

    /// Rows of all lanes.
    pub fn rows(&self) -> u32 {
        self.lanes.iter().map(|l| l.rows).sum()
    }

    /// Rows of the largest sequence.
    pub(super) fn sequence_most_rows(&self) -> u32 {
        self.sequences.iter().map(|s| s.rows).max().unwrap_or(0)
    }

    /// Rows of the largest lane.
    pub fn most_rows(&self) -> u32 {
        self.lanes.iter().map(|l| l.rows).max().unwrap_or(0)
    }
}

/// Each lane as one sequence.
fn whole(lanes: &[LaneRows]) -> Vec<Sequence> {
    let sequence = |(lane, of_lane): (usize, &LaneRows)| Sequence {
        lane,
        skipped: 0,
        rows: of_lane.rows,
    };
    lanes.iter().enumerate().map(sequence).collect()
}

/// Each row as one sequence.
fn apart(lanes: &[LaneRows]) -> Vec<Sequence> {
    let rows = |(lane, of_lane): (usize, &LaneRows)| {
        (0..of_lane.rows).map(move |skipped| Sequence {
            lane,
            skipped,
            rows: 1,
        })
    };
    lanes.iter().enumerate().flat_map(rows).collect()
}

/// A `SplashTreeRow` as two words: the path to the row, itself included, then
/// its parent and depth of 16 bits each.
pub(super) fn chain_row(row: u32) -> [u32; 2] {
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

    #[test]
    fn rows_apart_are_sequences_in_their_lanes() {
        let lanes = [(0, 1), (1, 2)].map(|(first, rows)| LaneRows { first, rows });
        let of = |lane, skipped, rows| Sequence {
            lane,
            skipped,
            rows,
        };
        assert_eq!(whole(&lanes), [of(0, 0, 1), of(1, 0, 2)]);
        assert_eq!(apart(&lanes), [of(0, 0, 1), of(1, 0, 1), of(1, 1, 1)]);
    }
}
