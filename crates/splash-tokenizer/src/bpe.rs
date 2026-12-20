//! Byte-level BPE merge application (HF `ignore_merges`).

use std::collections::HashMap;

use crate::error::TokenizerError;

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
    /// lowest rank wins, leftmost on equal rank.
    pub(crate) fn merge(&self, symbols: &[u32]) -> Vec<u32> {
        let mut cache = symbols.to_vec();
        loop {
            if cache.len() < 2 {
                break;
            }
            let mut best: Option<(usize, u32)> = None;
            for i in 0..cache.len() - 1 {
                let Some(&(rank, _)) = self.table.get(&(cache[i], cache[i + 1])) else {
                    continue;
                };
                if best.is_none_or(|(_, best_rank)| rank < best_rank) {
                    best = Some((i, rank));
                }
            }
            let Some((i, _)) = best else {
                break;
            };
            cache[i] = self.table[&(cache[i], cache[i + 1])].1;
            cache.remove(i + 1);
        }
        cache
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
        assert_eq!(bpe.merge(&[104, 101, 108]), vec![104, 300]);
    }

    #[test]
    fn chains_merges_until_no_pair_remains() {
        let bpe = table(&[(104, 101, 0, 256), (108, 108, 1, 257), (256, 257, 2, 258)]);
        assert_eq!(bpe.merge(&[104, 101, 108, 108]), vec![258]);
    }
}
