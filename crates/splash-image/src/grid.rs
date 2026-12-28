//! The grid of 28-pixel tokens a picture is resized into. Translated from
//! `nearest_grid` and `muse_size` of `server/images.py` of paperniuk/splash
//! 1.9.1-m1.1 (Apache-2.0; see NOTICE). Upstream takes the first of the nearest
//! grids in the order CPython lists a set of them, so that order is
//! reproduced here.

use crate::ImageError;

/// The side in pixels of a token: two 14-pixel patches.
pub(crate) const TOKEN_SIDE: u32 = 28;

/// Rows and columns of tokens.
pub(crate) type Tokens = (u32, u32);

/// The grid of at most `cells` tokens nearest the shape of a picture of
/// `height` by `width` pixels, both positive.
pub(crate) fn nearest_grid(height: u32, width: u32, cells: u32) -> Result<Tokens, ImageError> {
    let narrow = ImageError::TooNarrow { tokens: cells };
    let side = f64::from(TOKEN_SIDE);
    let (mut rows, mut columns) = (f64::from(height) / side, f64::from(width) / side);
    let ratio = columns / rows;
    let budget = f64::from(cells);
    if rows * columns > budget {
        rows = (budget / ratio).powf(0.5);
        columns = rows * ratio;
    }
    let mut candidates = [(0u64, 0u64); 4];
    let mut at = 0;
    for row in [rows.floor(), rows.ceil()] {
        for column in [columns.floor(), columns.ceil()] {
            candidates[at] = (row as u64, column as u64);
            at += 1;
        }
    }
    let shape = f64::from(height) / f64::from(width);
    let distance = |(row, column): (u64, u64)| (row as f64 / column as f64 - shape).abs();
    let mut best: Option<(u64, u64)> = None;
    for grid in set_order(candidates).into_iter().flatten() {
        let (row, column) = grid;
        let fits = row >= 1
            && column >= 1
            && row
                .checked_mul(column)
                .is_some_and(|c| c <= u64::from(cells));
        if fits && best.is_none_or(|nearest| distance(grid) < distance(nearest)) {
            best = Some(grid);
        }
    }
    // Both sides fit in the budget, which is a u32.
    best.map(|(row, column)| (row as u32, column as u32))
        .ok_or(narrow)
}

/// The slots of the set CPython builds from four pairs inserted in this order:
/// eight slots, open addressing with its perturbed probe.
fn set_order(pairs: [(u64, u64); 4]) -> [Option<(u64, u64)>; 8] {
    let mut slots = [None; 8];
    for pair in pairs {
        let mut perturb = tuple_hash(pair);
        let mut index = perturb & 7;
        loop {
            match slots[index as usize] {
                None => {
                    slots[index as usize] = Some(pair);
                    break;
                }
                Some(there) if there == pair => break,
                Some(_) => {
                    perturb >>= 5;
                    index = index.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb) & 7;
                }
            }
        }
    }
    slots
}

/// CPython's hash of a pair of small non-negative integers, each its own hash.
fn tuple_hash((first, second): (u64, u64)) -> u64 {
    const P1: u64 = 11_400_714_785_074_694_791;
    const P2: u64 = 14_029_467_366_897_019_727;
    const P5: u64 = 2_870_177_450_012_600_261;
    let mut hash = P5;
    for item in [first, second] {
        hash = hash.wrapping_add(item.wrapping_mul(P2));
        hash = hash.rotate_left(31).wrapping_mul(P1);
    }
    let hash = hash.wrapping_add(2 ^ P5 ^ 3_527_539);
    if hash == u64::MAX {
        1_546_275_796
    } else {
        hash
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Budget;

    #[test]
    fn grids_of_known_shapes() {
        for (height, width, rows, columns) in [
            (10, 10, 1, 1),
            (205, 301, 7, 10),
            (280, 196, 10, 7),
            (40, 2800, 1, 100),
            (2800, 40, 100, 2),
            (2000, 2400, 58, 70),
            (3000, 3000, 64, 64),
            (1, 57344, 1, 2048),
        ] {
            assert_eq!(
                nearest_grid(height, width, 4096),
                Ok((rows, columns)),
                "{height}x{width}"
            );
        }
    }

    #[test]
    fn a_square_between_two_sizes_takes_the_grid_upstreams_set_lists_first() {
        // Two sides of 1.5, 2.5 and 4.5 tokens: the square under and the one
        // over are as near, and the first of the set wins, small or large.
        for (side, tokens) in [(42, 1), (70, 3), (126, 4)] {
            assert_eq!(
                nearest_grid(side, side, 4096),
                Ok((tokens, tokens)),
                "{side}"
            );
        }
    }

    #[test]
    fn a_strip_over_the_budget_in_one_row_is_refused() {
        let narrow = ImageError::TooNarrow { tokens: 4096 };
        assert_eq!(nearest_grid(1, 200_000, 4096), Err(narrow));
        assert_eq!(nearest_grid(200_000, 1, 4096), Err(narrow));
    }

    #[test]
    #[ignore = "needs testdata/oracle/glimmer/vision"]
    fn grids_are_upstreams_for_every_shape_of_the_oracle() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../testdata/oracle/glimmer/vision/shapes.json"
        );
        let text = std::fs::read(path).expect("the oracle's shapes");
        type Shape = (u32, u32, u32, Option<u32>, Option<u32>);
        let shapes: Vec<Shape> = serde_json::from_slice(&text).expect("shapes");
        assert!(!shapes.is_empty());
        for (height, width, max_pixels, rows, columns) in shapes {
            let budget = Budget::from_max_pixels(max_pixels).expect("a cap");
            assert_eq!(
                nearest_grid(height, width, budget.tokens).ok(),
                rows.zip(columns),
                "{height}x{width} within {max_pixels}"
            );
        }
    }
}
