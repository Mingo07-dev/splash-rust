//! Blocks of weights made on every core.

use std::num::NonZero;
use std::thread;

/// `count` blocks one after the other, each made by its index, or `None` if one
/// of them cannot be.
pub(crate) fn fill_blocks<const BYTES: usize>(
    count: usize,
    block: impl Fn(usize) -> Option<[u8; BYTES]> + Sync,
) -> Option<Vec<u8>> {
    let mut blocks = vec![[0; BYTES]; count];
    let threads = thread::available_parallelism().map_or(1, NonZero::get);
    let share = count.div_ceil(threads).max(1);
    let filled = thread::scope(|scope| {
        let workers: Vec<_> = blocks
            .chunks_mut(share)
            .enumerate()
            .map(|(part, blocks)| {
                let block = &block;
                scope.spawn(move || {
                    let mut stored = blocks.iter_mut().zip(part * share..);
                    stored.all(|(to, index)| block(index).map(|made| *to = made).is_some())
                })
            })
            .collect();
        workers
            .into_iter()
            .all(|worker| worker.join().expect("a block's making does not panic"))
    });
    filled.then(|| blocks.into_flattened())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_keep_their_order_over_the_threads() {
        let bytes = fill_blocks(1000, |i| Some((i as u16).to_le_bytes())).unwrap();
        let want: Vec<u8> = (0..1000u16).flat_map(u16::to_le_bytes).collect();
        assert_eq!(bytes, want);
        assert_eq!(fill_blocks(0, |_| Some([0; 2])), Some(Vec::new()));
    }

    #[test]
    fn one_block_that_cannot_be_made_leaves_none() {
        for missing in [0, 500, 999] {
            assert!(fill_blocks(1000, |i| (i != missing).then_some([0; 4])).is_none());
        }
    }
}
