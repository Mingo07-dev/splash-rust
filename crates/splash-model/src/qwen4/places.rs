//! Where a lane's rows are for the rotary embedding, which turns a row by three
//! places: those of a text's tokens are one count, and those of a picture's
//! stay at its first token's and take its row and column besides. The count
//! goes on after the picture's longer side.
//!
//! The rule is that of paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/model/Runtime.cpp (`ropePosition`; Apache-2.0; see NOTICE).

use crate::target::PictureRows;

/// A row's place in time, down and across.
pub(super) type Place = [u32; 3];

/// What a lane's tokens leave for the places of those after them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Places {
    /// Tokens less the count that they took: the pictures' alone take less.
    behind: u32,
    /// The place of the first token of the block of the indexer that the last
    /// token left open.
    open: Place,
}

impl Places {
    /// The place of a text's token at `position`.
    pub fn text(&self, position: u32) -> Place {
        [position - self.behind; 3]
    }

    /// The places of the next `rows` rows of a prompt, the first at
    /// `committed`, some of which stand for `pictures`; what they leave.
    pub fn prompt(
        &self,
        committed: u32,
        rows: u32,
        pictures: &[PictureRows],
        block_tokens: u32,
    ) -> (Vec<Place>, Self) {
        let mut after = *self;
        let mut places = Vec::with_capacity(rows as usize);
        let mut picture_rows = pictures.iter().peekable();
        let mut row = 0;
        while row < rows {
            let Some(part) = picture_rows.next_if(|part| part.first == row) else {
                places.push(after.text(committed + row));
                row += 1;
                continue;
            };
            let (height, width) = (part.grid.token_rows(), part.grid.token_columns());
            let start = committed + row - part.skipped - after.behind;
            let locals = part.skipped..part.skipped + part.count;
            places.extend(locals.map(|at| [start, start + at / width, start + at % width]));
            if part.skipped + part.count == part.grid.tokens() {
                after.behind += part.grid.tokens() - height.max(width);
            }
            row += part.count;
        }
        after.open = after.first_of_open(committed, &places, block_tokens);
        (places, after)
    }

    /// The place of the first token of the block that is open after the rows at
    /// `places`, the first of which follows `committed` tokens.
    fn first_of_open(&self, committed: u32, places: &[Place], block_tokens: u32) -> Place {
        let first = (committed + places.len() as u32) / block_tokens * block_tokens;
        self.first_of_block(first, committed, places)
    }

    /// The place of the token at `first`, a block's first one: of the block
    /// open before the rows at `places`, of one of them or of a later token of a
    /// text.
    pub fn first_of_block(&self, first: u32, committed: u32, places: &[Place]) -> Place {
        match first.checked_sub(committed) {
            None => self.open,
            Some(row) => match places.get(row as usize) {
                Some(place) => *place,
                None => self.text(first),
            },
        }
    }

    /// What `rows` rows of a text after `committed` tokens leave.
    pub fn after_text(&self, committed: u32, rows: u32, block_tokens: u32) -> Self {
        let first = (committed + rows) / block_tokens * block_tokens;
        Self {
            open: self.first_of_block(first, committed, &[]),
            ..*self
        }
    }
}

// A picture's rows are a buffer, which needs an Apple-silicon Mac.
#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests {
    use std::ops::Range;

    use splash_metal::Device;

    use super::*;
    use crate::vision::PatchGrid;

    /// A tall picture, a wide one right after it, and one of a single token.
    const PICTURES: [(u32, [u32; 2]); 3] = [(3, [10, 4]), (13, [4, 12]), (30, [2, 2])];
    const TOKENS: u32 = 48;

    fn grid([height, width]: [u32; 2]) -> PatchGrid {
        PatchGrid::new(height, width).unwrap()
    }

    /// The place of a prompt's token, from the prompt's first one on.
    fn place_of(token: u32) -> Place {
        let mut next = 0;
        let mut at = 0;
        for (offset, sides) in PICTURES {
            if token < offset {
                break;
            }
            next += offset - at;
            let [height, width] = sides.map(|side| side / 2);
            let local = token - offset;
            if local < height * width {
                return [next, next + local / width, next + local % width];
            }
            next += height.max(width);
            at = offset + height * width;
        }
        [next + token - at; 3]
    }

    /// The parts of the pictures in a step.
    fn parts(device: &Device, step: &Range<u32>) -> Vec<PictureRows> {
        let part = |(offset, sides): (u32, [u32; 2])| {
            let grid = grid(sides);
            let first = step.start.max(offset);
            let end = step.end.min(offset + grid.tokens());
            (first < end).then(|| PictureRows {
                first: first - step.start,
                count: end - first,
                grid,
                skipped: first - offset,
                rows: device.buffer_with(&[0u16]).unwrap(),
            })
        };
        PICTURES.into_iter().filter_map(part).collect()
    }

    #[test]
    fn a_prompt_in_any_steps_has_the_same_places() {
        let device = Device::new().unwrap();
        let wanted: Vec<Place> = (0..TOKENS).map(place_of).collect();
        assert_eq!(wanted[3..6], [[3; 3], [3, 3, 4], [3, 4, 3]]);
        // After the tall one's five rows, then the wide one's six columns.
        assert_eq!((wanted[13], wanted[25]), ([8; 3], [14; 3]));
        for length in [1, 2, 3, 5, 7, 16, 47, 48] {
            let mut places = Places::default();
            let mut found = Vec::new();
            for start in (0..TOKENS).step_by(length) {
                let step = start..TOKENS.min(start + length as u32);
                let pictures = parts(&device, &step);
                let (rows, after) = places.prompt(start, step.end - start, &pictures, 4);
                // Every block that the step may end, and the one left open.
                for first in (start / 4 * 4..step.end).step_by(4) {
                    let place = places.first_of_block(first, start, &rows);
                    assert_eq!(place, wanted[first as usize], "block {first} by {length}");
                }
                if !step.end.is_multiple_of(4) {
                    assert_eq!(after.open, wanted[(step.end / 4 * 4) as usize]);
                }
                found.extend(rows);
                places = after;
            }
            assert!(found == wanted, "steps of {length}");
        }
    }

    #[test]
    fn a_text_goes_on_after_a_pictures_longer_side() {
        let device = Device::new().unwrap();
        // It ends in the second picture's first tokens' block.
        let (_, after) = Places::default().prompt(0, 14, &parts(&device, &(0..14)), 4);
        let (_, after) = after.prompt(14, 12, &parts(&device, &(14..26)), 4);
        assert_eq!(after.text(26), place_of(26));
        assert_eq!(after.open, place_of(24));
        let one = after.after_text(26, 1, 4);
        assert_eq!((one.open, one.text(27)), (place_of(24), place_of(27)));
        let next = one.after_text(27, 2, 4);
        assert_eq!(
            (next.open, next.text(29)),
            ([place_of(28)[0]; 3], place_of(29))
        );
        let first = |first| next.first_of_block(first, 29, &[]);
        assert_eq!(first(28), place_of(28));
    }

    #[test]
    fn a_text_alone_is_at_its_tokens() {
        let (places, after) = Places::default().prompt(5, 6, &[], 4);
        let wanted: Vec<Place> = (5..11).map(|at| [at; 3]).collect();
        assert!(places == wanted && after.open == [8; 3] && after.text(11) == [11; 3]);
    }
}
