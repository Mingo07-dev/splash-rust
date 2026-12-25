//! The rows of a step: each lane's block of them, or a part of one's prompt.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/metal/abi/VerifyTree.h (Apache-2.0; see NOTICE). Changes: only the
//! trees of [`Tree`], and prompts.

use splash_metal::{Buffer, Device};

use super::tree::{chain_path, row_words};
use super::{LaneRows, MAX_LANES, Tree};
use crate::{ModelError, Result};

/// The most rows of one lane's block (`SPLASH_TARGET_VERIFY_ROWS`).
pub const MAX_BLOCK_ROWS: u32 = 16;
/// The most rows of a prompt's step (`SPLASH_PREFILL_TOKEN_BUDGET`): the
/// attention kernels skip a longer one without an error.
pub const MAX_PROMPT_ROWS: u32 = 2048;

/// Rows that the attention reads together: a lane's, or one of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Sequence {
    pub lane: usize,
    /// The lane's rows before these, and how many of them they follow.
    pub skipped: u32,
    pub depth: u32,
    pub rows: u32,
}

/// The blocks of a step's lanes, one after another. A prompt's rows are all
/// kept, so they are no tree to choose from and may be any number.
#[derive(Clone, Debug)]
pub struct Block {
    lanes: Vec<LaneRows>,
    /// A lane's rows each, none of a prompt.
    trees: Vec<Tree>,
    /// `SplashLaneRows` a lane.
    pub(super) lane_rows: Buffer,
    /// What the attention reads, in the rows' order: [`MAX_LANES`] at most.
    pub(super) sequences: Vec<Sequence>,
    /// `SplashLaneRows` a sequence.
    pub(super) sequence_rows: Buffer,
    /// Whether a sequence's rows see one another by the tree, or by their
    /// positions.
    pub(super) by_tree: bool,
    /// `SplashTreeRow` a row; of a prompt, which has no tree, its first row's.
    pub(super) tree: Buffer,
    /// The same as if each row's path were the first rows of its lane: for what
    /// goes by the rows' positions.
    pub(super) straight: Buffer,
    prompt: bool,
}

impl Block {
    /// Lanes of `rows` rows each, every row following the one before it.
    pub fn chains(device: &Device, rows: &[u32]) -> Result<Self> {
        let trees: Result<Vec<_>> = rows.iter().map(|&rows| Tree::chain(rows)).collect();
        Self::decode(device, &trees?)
    }

    /// Lanes of these rows, with the attention reading each row as in a step of
    /// its own: up to [`MAX_LANES`] rows in all.
    pub fn rows_apart(device: &Device, trees: &[Tree]) -> Result<Self> {
        let mut block = Self::decode(device, trees)?;
        let all = block.rows();
        if all as usize > MAX_LANES {
            return Err(ModelError::Unsupported(format!("{all} rows apart")));
        }
        block.sequences = apart(trees);
        let sequence_rows: Vec<u32> = (0..all).flat_map(|row| [row, 1]).collect();
        block.sequence_rows = device.buffer_with(&sequence_rows)?;
        block.by_tree = false;
        Ok(block)
    }

    fn decode(device: &Device, trees: &[Tree]) -> Result<Self> {
        if !(1..=MAX_LANES).contains(&trees.len()) {
            return Err(ModelError::Unsupported(format!("{} lanes", trees.len())));
        }
        let mut first = 0;
        let lanes: Vec<_> = trees
            .iter()
            .map(Tree::rows)
            .map(|rows| {
                let lane = LaneRows { first, rows };
                first += rows;
                lane
            })
            .collect();
        let lane_rows: Vec<u32> = lanes.iter().flat_map(|l| [l.first, l.rows]).collect();
        let lane_rows = device.buffer_with(&lane_rows)?;
        let paths = trees.iter().flat_map(Tree::paths).copied();
        let tree: Vec<u32> = paths.clone().flat_map(row_words).collect();
        let straight: Vec<u32> = paths.map(straight).flat_map(row_words).collect();
        Ok(Self {
            sequences: whole(&lanes),
            lanes,
            trees: trees.to_vec(),
            sequence_rows: lane_rows.clone(),
            lane_rows,
            tree: device.buffer_with(&tree)?,
            straight: device.buffer_with(&straight)?,
            by_tree: true,
            prompt: false,
        })
    }

    /// One lane's next `rows` rows of a prompt.
    pub fn prompt(device: &Device, rows: u32) -> Result<Self> {
        if !(1..=MAX_PROMPT_ROWS).contains(&rows) {
            return Err(ModelError::Unsupported(format!("a prompt of {rows} rows")));
        }
        let lane_rows = device.buffer_with(&[0, rows])?;
        let tree = device.buffer_with(&row_words(chain_path(0)))?;
        let lanes = vec![LaneRows { first: 0, rows }];
        Ok(Self {
            sequences: whole(&lanes),
            lanes,
            trees: Vec::new(),
            sequence_rows: lane_rows.clone(),
            straight: tree.clone(),
            tree,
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

    /// The rows of each lane, none of a prompt.
    pub fn trees(&self) -> &[Tree] {
        &self.trees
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

/// The path of a chain that is as long as `path`.
fn straight(path: u32) -> u32 {
    chain_path(path.count_ones() - 1)
}

/// Each lane as one sequence.
fn whole(lanes: &[LaneRows]) -> Vec<Sequence> {
    let sequence = |(lane, of_lane): (usize, &LaneRows)| Sequence {
        lane,
        skipped: 0,
        depth: 0,
        rows: of_lane.rows,
    };
    lanes.iter().enumerate().map(sequence).collect()
}

/// Each row as one sequence.
fn apart(trees: &[Tree]) -> Vec<Sequence> {
    let rows = |(lane, tree): (usize, &Tree)| {
        let sequence = |skipped| Sequence {
            lane,
            skipped,
            depth: tree.depth(skipped),
            rows: 1,
        };
        (0..tree.rows()).map(sequence).collect::<Vec<_>>()
    };
    trees.iter().enumerate().flat_map(rows).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(lane: usize, skipped: u32, depth: u32, rows: u32) -> Sequence {
        Sequence {
            lane,
            skipped,
            depth,
            rows,
        }
    }

    #[test]
    fn rows_apart_are_sequences_in_their_lanes() {
        let lanes = [(0, 1), (1, 3)].map(|(first, rows)| LaneRows { first, rows });
        assert_eq!(whole(&lanes), [of(0, 0, 0, 1), of(1, 0, 0, 3)]);
        let trees = [Tree::chain(1).unwrap(), Tree::after(&[0, 0]).unwrap()];
        let rows = [
            of(0, 0, 0, 1),
            of(1, 0, 0, 1),
            of(1, 1, 1, 1),
            of(1, 2, 1, 1),
        ];
        assert_eq!(apart(&trees), rows);
    }

    #[test]
    fn a_straight_path_has_no_gaps() {
        assert_eq!([0b1, 0b101, 0b110101].map(straight), [0b1, 0b11, 0b1111]);
    }
}
