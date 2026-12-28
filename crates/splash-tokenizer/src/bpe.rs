//! Byte-level BPE merge application (HF `ignore_merges`).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::error::TokenizerError;

/// Stands for a symbol merged into the one before it; no token has this id.
const GONE: u32 = u32::MAX;

/// Merge table: an adjacent symbol pair maps to its rank and merged id.
#[derive(Debug)]
pub(crate) struct Bpe {
    table: HashMap<(u32, u32), (u32, u32)>,
}

/// Splits a merge line into its two token strings.
///
/// A line is `"<a> <b>"` with exactly one ASCII space.
fn split_merge(line: &str) -> Option<(&str, &str)> {
    let mut parts = line.split(' ');
    let a = parts.next()?;
    let b = parts.next()?;
    if parts.next().is_some() || a.is_empty() || b.is_empty() {
        return None;
    }
    Some((a, b))
}

/// Builds the `InvalidMerge` error for line `index`.
fn invalid_merge(index: usize, line: &str) -> TokenizerError {
    TokenizerError::InvalidMerge {
        index,
        merge: line.to_owned(),
    }
}

impl Bpe {
    /// Builds the merge table from raw `"<a> <b>"` lines.
    pub(crate) fn new(merges: &[&str], ids: &HashMap<String, u32>) -> Result<Self, TokenizerError> {
        let mut table = HashMap::with_capacity(merges.len());
        for (index, line) in merges.iter().enumerate() {
            let Some((a, b)) = split_merge(line) else {
                return Err(invalid_merge(index, line));
            };
            let Some(&a_id) = ids.get(a) else {
                return Err(invalid_merge(index, line));
            };
            let Some(&b_id) = ids.get(b) else {
                return Err(invalid_merge(index, line));
            };
            let merged = format!("{a}{b}");
            let Some(&merged_id) = ids.get(merged.as_str()) else {
                return Err(invalid_merge(index, line));
            };
            let rank = u32::try_from(index).map_err(|_| invalid_merge(index, line))?;
            table.insert((a_id, b_id), (rank, merged_id));
        }
        Ok(Self { table })
    }

    /// Applies merges until no adjacent pair can merge: the pair with the
    /// lowest rank wins, leftmost on equal rank. The time grows about as the
    /// length does, for one word may be as long as a request.
    pub(crate) fn merge(&self, mut symbols: Vec<u32>) -> Vec<u32> {
        let count = symbols.len();
        // The places before and after each one, without those merged away.
        let mut before: Vec<usize> = (0..count).map(|at| at.wrapping_sub(1)).collect();
        let mut after: Vec<usize> = (1..=count).collect();
        let pair = |symbols: &[u32], left: usize, right: usize| {
            let (&a, &b) = (symbols.get(left)?, symbols.get(right)?);
            let &(rank, merged) = self.table.get(&(a, b))?;
            Some(Reverse((rank, left, merged)))
        };
        let first = (1..count).filter_map(|right| pair(&symbols, right - 1, right));
        let mut pairs: BinaryHeap<_> = first.collect();
        while let Some(best) = pairs.pop() {
            let Reverse((_, left, merged)) = best;
            let right = after[left];
            if pair(&symbols, left, right) != Some(best) {
                // One of the two has been merged with another since.
                continue;
            }
            symbols[left] = merged;
            symbols[right] = GONE;
            after[left] = after[right];
            if let Some(before) = before.get_mut(after[left]) {
                *before = left;
            }
            pairs.extend(pair(&symbols, before[left], left));
            pairs.extend(pair(&symbols, left, after[left]));
        }
        symbols.retain(|&symbol| symbol != GONE);
        symbols
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a table directly from `(a, b, rank, merged)` entries.
    fn table(entries: &[(u32, u32, u32, u32)]) -> Bpe {
        let mut table = HashMap::new();
        for &(a, b, rank, merged) in entries {
            table.insert((a, b), (rank, merged));
        }
        Bpe { table }
    }

    #[test]
    fn lowest_rank_wins_over_leftmost() {
        let bpe = table(&[(104, 101, 1, 256), (101, 108, 0, 300)]);
        assert_eq!(bpe.merge(vec![104, 101, 108]), vec![104, 300]);
    }

    #[test]
    fn chains_merges_until_no_pair_remains() {
        let bpe = table(&[(104, 101, 0, 256), (108, 108, 1, 257), (256, 257, 2, 258)]);
        assert_eq!(bpe.merge(vec![104, 101, 108, 108]), vec![258]);
    }

    /// The rule as it reads: the best pair of all, again and again.
    fn merge_by_the_rule(bpe: &Bpe, mut symbols: Vec<u32>) -> Vec<u32> {
        let rank_at = |symbols: &[u32], left: usize| {
            let found = bpe.table.get(&(symbols[left], symbols[left + 1]));
            found.map(|&(rank, merged)| (rank, left, merged))
        };
        while let Some((_, left, merged)) = (1..symbols.len())
            .filter_map(|right| rank_at(&symbols, right - 1))
            .min()
        {
            symbols[left] = merged;
            symbols.remove(left + 1);
        }
        symbols
    }

    #[test]
    fn every_word_is_merged_by_the_rule() {
        // Merges of three letters and of what comes of them.
        let bpe = table(&[
            (0, 1, 4, 3),
            (1, 1, 1, 4),
            (2, 0, 3, 5),
            (3, 2, 0, 6),
            (4, 4, 5, 7),
            (0, 0, 2, 8),
            (8, 8, 6, 9),
            (5, 6, 7, 10),
        ]);
        for length in 0..=9 {
            for word in 0..3_u32.pow(length) {
                let letters = (0..length).map(|at| word / 3_u32.pow(at) % 3);
                let letters: Vec<u32> = letters.collect();
                let want = merge_by_the_rule(&bpe, letters.clone());
                assert_eq!(bpe.merge(letters.clone()), want, "{letters:?}");
            }
        }
    }

    #[test]
    fn a_word_as_long_as_a_request_is_merged() {
        let bpe = table(&[(0, 0, 0, 1), (1, 1, 1, 2), (2, 2, 2, 3)]);
        assert_eq!(
            bpe.merge(vec![0; 800_004]),
            [vec![3; 100_000], vec![2]].concat()
        );
    }
}
