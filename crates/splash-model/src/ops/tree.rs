//! The rows of a lane's decode step as a tree of guesses.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/metal/abi/VerifyTree.h (Apache-2.0; see NOTICE). Changes: only trees
//! of which one path goes on.

use super::block::MAX_BLOCK_ROWS;
use crate::{ModelError, Result};

/// The parent of a tree's first row.
const NO_PARENT: u32 = 0xFFFF;

/// The rows of a lane's block, each of which follows its parent alone. Of the
/// rows after one parent only the last has rows after it, so that a recurrence
/// goes down one path and looks at each other row in passing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tree {
    /// The rows from the first to each row, itself included, as a mask.
    paths: Vec<u32>,
}

impl Tree {
    /// `rows` rows, each after the one before it.
    pub fn chain(rows: u32) -> Result<Self> {
        check_rows(rows as usize)?;
        Ok(Self {
            paths: (0..rows).map(chain_path).collect(),
        })
    }

    /// A first row and the ones after it, of which `parents` has the parents:
    /// each the row before it, or that row's own parent.
    pub fn after(parents: &[u32]) -> Result<Self> {
        check_rows(1 + parents.len())?;
        let mut paths = vec![0b1];
        let mut before = None;
        for (last, &parent) in (0..).zip(parents) {
            if parent != last && before != Some(parent) {
                return Err(ModelError::Unsupported(format!("a tree of {parents:?}")));
            }
            paths.push(paths[parent as usize] | 2 << last);
            before = Some(parent);
        }
        Ok(Self { paths })
    }

    pub fn rows(&self) -> u32 {
        self.paths.len() as u32
    }

    /// Whether every row follows the one before it.
    pub fn is_chain(&self) -> bool {
        self.paths.last() == Some(&chain_path(self.rows() - 1))
    }

    /// Rows before `row` on its path.
    pub fn depth(&self, row: u32) -> u32 {
        self.path(row).count_ones() - 1
    }

    /// The rows from the first to `row`, itself included, as a mask.
    pub fn path(&self, row: u32) -> u32 {
        self.paths[row as usize]
    }

    /// [`Self::path`] of every row.
    pub fn paths(&self) -> &[u32] {
        &self.paths
    }

    /// The rows right after `row`.
    pub fn after_row(&self, row: u32) -> impl Iterator<Item = u32> {
        let before = self.path(row);
        (row + 1..self.rows()).filter(move |&next| self.path(next) == before | 1 << next)
    }

    /// Whether `path` leads from the first row to one of the others, or is it.
    pub fn holds(&self, path: u32) -> bool {
        self.paths.contains(&path)
    }
}

fn check_rows(rows: usize) -> Result<()> {
    if (1..=MAX_BLOCK_ROWS as usize).contains(&rows) {
        return Ok(());
    }
    Err(ModelError::Unsupported(format!("a block of {rows} rows")))
}

/// The path to a chain's `row`.
pub(super) fn chain_path(row: u32) -> u32 {
    (2 << row) - 1
}

/// The `SplashTreeRow` of the last row of `path` as two words: the path, then
/// the row's parent and depth of 16 bits each.
pub(super) fn row_words(path: u32) -> [u32; 2] {
    let before = path & !(1 << path.ilog2());
    let parent = before.checked_ilog2().unwrap_or(NO_PARENT);
    [path, parent | before.count_ones() << 16]
}

/// The rows of a path, first to last.
pub fn path_rows(path: u32) -> impl Iterator<Item = u32> {
    (0..u32::BITS).filter(move |row| path >> row & 1 == 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(tree: &Tree) -> Vec<[u32; 2]> {
        tree.paths().iter().map(|&path| row_words(path)).collect()
    }

    #[test]
    fn a_chains_row_follows_all_before_it() {
        let words = words(&Tree::chain(16).unwrap());
        assert_eq!(words[0], [0b1, 0xFFFF]);
        assert_eq!(words[3], [0b1111, 3 << 16 | 2]);
        assert_eq!(words[15], [0xFFFF, 15 << 16 | 14]);
        assert_eq!(Tree::after(&[0, 1, 2]).unwrap(), Tree::chain(4).unwrap());
        assert_eq!(Tree::after(&[]).unwrap(), Tree::chain(1).unwrap());
        assert!(Tree::chain(0).is_err() && Tree::chain(17).is_err());
    }

    /// Rows 1 and 2 after 0, 3 and 4 after 2, 5 after 4.
    #[test]
    fn a_row_follows_its_parents_path() {
        let tree = Tree::after(&[0, 0, 2, 2, 4]).unwrap();
        let paths = [0b1, 0b11, 0b101, 0b1101, 0b10101, 0b110101];
        assert_eq!(tree.rows(), 6);
        assert!(!tree.is_chain() && Tree::after(&[0, 1]).unwrap().is_chain());
        assert_eq!(tree.paths(), paths);
        let depths: Vec<_> = (0..6).map(|r| tree.depth(r)).collect();
        assert_eq!(depths, [0, 1, 1, 2, 2, 3]);
        let words = words(&tree);
        assert_eq!(words[1], [0b11, 1 << 16]);
        assert_eq!(words[2], [0b101, 1 << 16]);
        assert_eq!(words[5], [0b110101, 3 << 16 | 4]);
        assert_eq!(path_rows(0b110101).collect::<Vec<_>>(), [0, 2, 4, 5]);
        let after = [0, 1, 2, 4, 5].map(|row| tree.after_row(row).collect::<Vec<_>>());
        assert_eq!(after, [vec![1, 2], vec![], vec![3, 4], vec![5], vec![]]);
    }

    #[test]
    fn it_holds_the_paths_of_its_rows() {
        let tree = Tree::after(&[0, 0, 2]).unwrap();
        assert!([0b1, 0b11, 0b101, 0b1101].iter().all(|&p| tree.holds(p)));
        assert!(
            ![0, 0b10, 0b111, 0b1001, 0b10001]
                .iter()
                .any(|&p| tree.holds(p))
        );
    }

    #[test]
    fn rows_after_a_row_that_was_left_are_refused() {
        // After row 1 came its sibling 2: nothing may follow 1 any more.
        assert!(Tree::after(&[0, 0, 1]).is_err());
        assert!(Tree::after(&[0, 1, 0]).is_err());
        assert!(Tree::after(&[1]).is_err());
        assert!(Tree::after(&[0, 2]).is_err());
        assert!(Tree::after(&[0; 15]).is_ok());
        assert!(Tree::after(&[0; 16]).is_err());
    }
}
