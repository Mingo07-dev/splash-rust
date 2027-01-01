//! The grid of tokens a picture is resized into. Translated from
//! `nearest_grid`, `muse_size` and `smart_resize` of `server/images.py` of
//! paperniuk/splash 1.9.1-m1.1 (Apache-2.0; see NOTICE).

use crate::{Budget, ImageError, Processor};

/// Rows and columns of tokens.
pub(crate) type Tokens = (u32, u32);

/// The most pixels NemoChonk's tower takes along a side (`image_size` of its
/// projector).
const LONGEST_SIDE: u32 = 1540;

/// The grid of at most `cells` tokens nearest the shape of a picture of
/// `height` by `width` pixels, both positive. Upstream takes the first of the
/// nearest in the order CPython lists a set of them, so that order is
/// reproduced here.
pub(crate) fn nearest_grid(height: u32, width: u32, cells: u32) -> Result<Tokens, ImageError> {
    let narrow = ImageError::TooNarrow { tokens: cells };
    let side = f64::from(Processor::Glimmer.token_side());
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

/// Qwen's grid of 32-pixel tokens for a picture of `height` by `width` pixels,
/// both positive and neither over 200 times the other: each side rounded, or
/// both scaled to have no more than `max_pixels` and, if that allows, no fewer
/// than 65,536.
pub(crate) fn smart_resize(height: u32, width: u32, max_pixels: u32) -> Tokens {
    let side = Processor::Qwen4.token_side();
    let cell = u64::from(side * side);
    let (most, least) = (
        u64::from(max_pixels),
        u64::from(*Budget::MAX_PIXELS.start()),
    );
    let (h, w, side) = (f64::from(height), f64::from(width), f64::from(side));
    let source = u64::from(height) * u64::from(width);
    let rounded = |pixels: f64| (pixels / side).round_ties_even() as u64;
    let (mut rows, mut columns) = (rounded(h), rounded(w));
    if rows * columns * cell > most {
        let beta = (source as f64 / f64::from(max_pixels)).sqrt();
        let under = |pixels: f64| ((pixels / beta / side).floor() as u64).max(1);
        (rows, columns) = (under(h), under(w));
    } else if rows * columns * cell < least {
        let beta = (least as f64 / source as f64).sqrt();
        let over = |pixels: f64| (pixels * beta / side).ceil() as u64;
        (rows, columns) = (over(h), over(w));
    }
    // What was scaled up may be too large again.
    shrunk((rows, columns), most / cell)
}

/// The grid of at most `cells` tokens, one or more, that takes the fewest lines
/// from the longer side of `rows` by `columns`.
fn shrunk((mut rows, mut columns): (u64, u64), cells: u64) -> Tokens {
    while rows * columns > cells {
        if rows >= columns && rows > 1 {
            rows -= 1;
        } else {
            columns -= 1;
        }
    }
    // Both fit in the budget, which is a u32.
    (rows as u32, columns as u32)
}

/// Pixtral's grid of 28-pixel tokens for a picture of `height` by `width`
/// pixels, both positive: both sides scaled so that neither is over
/// [`LONGEST_SIDE`], and then whole tokens that hold them. The rule is
/// llama.cpp's (tools/mtmd/mtmd-image.cpp, e805ea6e); a cap under the square of
/// the longest side, `max_pixels`, is of this crate.
pub(crate) fn within_side(height: u32, width: u32, max_pixels: u32) -> Tokens {
    let side = Processor::NemoChonk.token_side();
    let source = f64::from(height) * f64::from(width);
    let ratio = (f64::from(height.max(width)) / f64::from(LONGEST_SIDE))
        .max((source / f64::from(max_pixels)).sqrt())
        .max(1.0);
    let tokens = |pixels: u32| {
        let scaled = (f64::from(pixels) / ratio).round_ties_even() as u64;
        scaled.max(1).div_ceil(u64::from(side))
    };
    let cells = u64::from(max_pixels / (side * side));
    shrunk((tokens(height), tokens(width)), cells)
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
    fn qwens_grids_of_known_shapes() {
        const MOST: u32 = 4_194_304;
        for (height, width, max_pixels, rows, columns) in [
            // Rounded, a half to the even side.
            (320, 640, MOST, 10, 20),
            (336, 368, MOST, 10, 12),
            // Scaled up to the least, and down to the most.
            (10, 10, MOST, 8, 8),
            (3000, 3000, MOST, 64, 64),
            (1, 200, MOST, 1, 114),
            // Up, and then down again under a small cap.
            (1, 200, 65_536, 1, 64),
        ] {
            assert_eq!(
                smart_resize(height, width, max_pixels),
                (rows, columns),
                "{height}x{width}"
            );
        }
    }

    #[test]
    fn pixtrals_grids_of_known_shapes() {
        const MOST: u32 = 4_194_304;
        for (height, width, max_pixels, rows, columns) in [
            // As large as it is, in tokens that are not all full.
            (10, 10, MOST, 1, 1),
            (28, 29, MOST, 1, 2),
            // Down to the longest side; a half goes to the even pixel.
            (3000, 4000, MOST, 42, 55),
            (3080, 57, MOST, 55, 1),
            (1, 100_000, MOST, 1, 55),
            (1540, 1540, MOST, 55, 55),
            // Under a smaller cap: no more than 83 tokens.
            (1540, 1540, 65_536, 9, 9),
            (1, 1540, 65_536, 1, 55),
        ] {
            assert_eq!(
                within_side(height, width, max_pixels),
                (rows, columns),
                "{height}x{width}"
            );
        }
    }

    #[test]
    #[ignore = "needs testdata/oracle/nemo/vision"]
    fn pixtrals_grids_are_the_references_for_every_shape_of_the_oracle() {
        shapes_match("nemo", Processor::NemoChonk);
    }

    #[test]
    #[ignore = "needs testdata/oracle/glimmer/vision"]
    fn grids_are_upstreams_for_every_shape_of_the_oracle() {
        shapes_match("glimmer", Processor::Glimmer);
    }

    #[test]
    #[ignore = "needs testdata/oracle/qwen4/vision"]
    fn qwens_grids_are_upstreams_for_every_shape_of_the_oracle() {
        shapes_match("qwen4", Processor::Qwen4);
    }

    fn shapes_match(family: &str, processor: Processor) {
        let oracle = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/oracle");
        let path = format!("{oracle}/{family}/vision/shapes.json");
        let text = std::fs::read(path).expect("the oracle's shapes");
        type Shape = (u32, u32, u32, Option<u32>, Option<u32>);
        let shapes: Vec<Shape> = serde_json::from_slice(&text).expect("shapes");
        assert!(!shapes.is_empty());
        for (height, width, max_pixels, rows, columns) in shapes {
            let budget = Budget::from_max_pixels(max_pixels).expect("a cap");
            assert_eq!(
                processor.tokens((height, width), false, budget).ok(),
                rows.zip(columns),
                "{height}x{width} within {max_pixels}"
            );
        }
    }
}
