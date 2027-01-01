//! A picture's patches and the order Muse Glimmer's tower keeps them in: cut
//! into windows of [`WINDOW`] patches a side from the top left, those at the right and at
//! the bottom smaller; the windows row by row, and the patches of each row by
//! row. A window is then one run of rows.
//!
//! The order is that of paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/metal/kernels/shared/muse_glimmer_vision.metal (Apache-2.0; see
//! NOTICE).

use super::CHANNELS;
use super::glimmer::dimensions::MUSE_GLIMMER;
use crate::{ModelError, Result};

const WINDOW: u32 = MUSE_GLIMMER.window;
/// Patches of the side of the square that one row stands for, in every tower.
const MERGE: u32 = 2;
/// The most patches of a picture.
pub const MAX_PATCHES: u32 = 16_384;

/// A picture's size in patches: an even number of them a side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PatchGrid {
    height: u32,
    width: u32,
    breaks: bool,
}

/// The rows of a window's patches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub first: u32,
    pub rows: u32,
}

impl PatchGrid {
    /// `height` x `width` patches, up to [`MAX_PATCHES`] together.
    pub fn new(height: u32, width: u32) -> Result<Self> {
        let whole = |side: u32| side > 0 && side.is_multiple_of(MERGE);
        let patches = u64::from(height) * u64::from(width);
        if !whole(height) || !whole(width) || patches > u64::from(MAX_PATCHES) {
            return Err(ModelError::Unsupported(format!(
                "a picture of {height} x {width} patches: its sides take a multiple of {MERGE}, \
                 {MAX_PATCHES} in all at most"
            )));
        }
        Ok(Self {
            height,
            width,
            breaks: false,
        })
    }

    /// The same picture whose rows of squares have a row between them in the
    /// text model's prompt.
    pub fn with_breaks(self) -> Self {
        Self {
            breaks: true,
            ..self
        }
    }

    pub fn breaks(self) -> bool {
        self.breaks
    }

    pub fn height(self) -> u32 {
        self.height
    }

    pub fn width(self) -> u32 {
        self.width
    }

    pub fn patches(self) -> u32 {
        self.height * self.width
    }

    /// Rows the picture takes in the text model's prompt: one a square, and the
    /// breaks.
    pub fn tokens(self) -> u32 {
        let breaks = if self.breaks {
            self.token_rows() - 1
        } else {
            0
        };
        self.squares() + breaks
    }

    /// The squares of patches that a row stands for.
    pub fn squares(self) -> u32 {
        self.patches() / (MERGE * MERGE)
    }

    /// Those from the picture's top to its bottom.
    pub fn token_rows(self) -> u32 {
        self.height / MERGE
    }

    /// Those from its left to its right.
    pub fn token_columns(self) -> u32 {
        self.width / MERGE
    }

    /// Bytes of the picture's pixels, red, green and blue of each row by row,
    /// in patches of `patch` pixels a side.
    pub fn pixel_bytes(self, patch: u32) -> usize {
        (self.patches() * patch * patch * CHANNELS) as usize
    }

    pub fn windows(self) -> impl Iterator<Item = Window> {
        let sides = |length: u32| {
            let starts = (0..length).step_by(WINDOW as usize);
            starts.map(move |start| WINDOW.min(length - start))
        };
        let windows = sides(self.height)
            .flat_map(move |height| sides(self.width).map(move |width| height * width));
        windows.scan(0, |next, rows| {
            let first = *next;
            *next += rows;
            Some(Window { first, rows })
        })
    }

    /// The row and the column of the picture of each patch, in order.
    pub fn positions(self) -> impl Iterator<Item = (u32, u32)> {
        let starts = |length: u32| (0..length).step_by(WINDOW as usize);
        let corners = starts(self.height)
            .flat_map(move |top| starts(self.width).map(move |left| (top, left)));
        corners.flat_map(move |(top, left)| {
            let bottom = self.height.min(top + WINDOW);
            let right = self.width.min(left + WINDOW);
            (top..bottom).flat_map(move |row| (left..right).map(move |column| (row, column)))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(height: u32, width: u32) -> PatchGrid {
        PatchGrid::new(height, width).unwrap()
    }

    #[test]
    fn sides_are_even_and_the_patches_bounded() {
        for (height, width) in [(2, 2), (34, 2), (128, 128), (2, 8192)] {
            assert_eq!(grid(height, width).patches(), height * width);
        }
        let refused = [
            (0, 2),
            (2, 0),
            (3, 2),
            (2, 5),
            (128, 130),
            (2, 8194),
            (65_536, 65_536),
            (u32::MAX - 1, u32::MAX - 1),
        ];
        for (height, width) in refused {
            assert!(PatchGrid::new(height, width).is_err(), "{height}, {width}");
        }
    }

    #[test]
    fn windows_follow_each_other_row_by_row() {
        let rows = |height, width| {
            let windows: Vec<Window> = grid(height, width).windows().collect();
            let mut next = 0;
            for window in &windows {
                assert_eq!(window.first, next);
                next += window.rows;
            }
            assert_eq!(next, height * width);
            windows.iter().map(|w| w.rows).collect::<Vec<_>>()
        };
        assert_eq!(rows(2, 2), [4]);
        assert_eq!(rows(34, 2), [64, 4]);
        assert_eq!(rows(40, 70), [1024, 1024, 192, 256, 256, 48]);
    }

    #[test]
    fn a_windows_patches_are_next_to_each_other() {
        let grid = grid(40, 70);
        let positions: Vec<(u32, u32)> = grid.positions().collect();
        assert_eq!(positions.len(), 2800);
        assert_eq!(positions[..2], [(0, 0), (0, 1)]);
        assert_eq!((positions[31], positions[32]), ((0, 31), (1, 0)));
        for window in grid.windows() {
            let run = &positions[window.first as usize..][..window.rows as usize];
            let (top, left) = run[0];
            let inside = |&(row, column): &(u32, u32)| {
                (row / 32, column / 32) == (top / 32, left / 32) && row >= top && column >= left
            };
            assert!(run.iter().all(inside) && run.is_sorted());
        }
    }

    #[test]
    fn a_picture_is_a_row_for_every_four_patches() {
        let grid = grid(34, 2);
        assert_eq!((grid.tokens(), grid.pixel_bytes(14)), (17, 34 * 2 * 588));
        let broken = grid.with_breaks();
        assert_eq!((broken.tokens(), broken.squares()), (17 + 16, 17));
    }
}
