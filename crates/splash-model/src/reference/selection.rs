//! The blocks a row attends sparsely, and the lists its tile reads them by.

/// The score of each block for a row: its query heads' products with the
/// block's key, those below zero left out, over the root of the key's width.
pub fn block_scores(queries: &[f32], keys: &[f32], width: usize) -> Vec<f32> {
    let score = |key: &[f32]| {
        let heads = queries.chunks_exact(width).map(|query| {
            let products = query.iter().zip(key);
            let product: f64 = products.map(|(&q, &k)| f64::from(q) * f64::from(k)).sum();
            product.max(0.0)
        });
        (heads.sum::<f64>() / (width as f64).sqrt()) as f32
    };
    keys.chunks_exact(width).map(score).collect()
}

/// The blocks a row attends, in order: the `most` highest of its complete
/// blocks' scores, the earlier of equal ones, and always the open block.
pub fn select_blocks(scores: &[f32], most: usize) -> Vec<u32> {
    let mut blocks: Vec<u32> = (0..scores.len() as u32).collect();
    // Stable, so equal scores keep the blocks' order.
    blocks.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]));
    blocks.truncate(most);
    blocks.push(scores.len() as u32);
    blocks.sort_unstable();
    blocks
}

/// A tile's list from the blocks each of its rows attends: every block some
/// row does, above eight bits that name those rows. The tile's last row is
/// token `tokens - 1`, and later blocks hold nothing to attend.
pub fn block_list(rows: &[Vec<u32>], tokens: u32) -> Vec<u32> {
    let entry = |block: u32| {
        let attending = rows.iter().enumerate();
        let bits = attending.map(|(r, blocks)| u32::from(blocks.contains(&block)) << r);
        (block, bits.sum::<u32>())
    };
    (0..tokens.div_ceil(4))
        .map(entry)
        .filter(|&(_, bits)| bits != 0)
        .map(|(block, bits)| block << 8 | bits)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_score_leaves_out_the_heads_that_disagree() {
        let queries = [1.0, 2.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0];
        let keys = [2.0, 1.0, 9.0, 9.0, -4.0, 0.0, 0.0, 0.0];
        assert_eq!(block_scores(&queries, &keys, 4), [2.0, 2.0]);
    }

    #[test]
    fn the_earlier_of_equal_blocks_and_the_open_one_are_selected() {
        let scores = [1.0, 3.0, 1.0, 1.0, 2.0];
        assert_eq!(select_blocks(&scores, 3), [0, 1, 4, 5]);
        assert_eq!(select_blocks(&scores, 5), [0, 1, 2, 3, 4, 5]);
        assert_eq!(select_blocks(&[], 3), [0]);
    }

    #[test]
    fn a_list_names_the_rows_of_each_block() {
        let rows = [vec![0, 2], vec![2, 3]];
        assert_eq!(block_list(&rows, 13), [0b01, 2 << 8 | 0b11, 3 << 8 | 0b10]);
        // The second row ends block 2, so block 3 is empty.
        assert_eq!(block_list(&rows, 12), [0b01, 2 << 8 | 0b11]);
    }
}
