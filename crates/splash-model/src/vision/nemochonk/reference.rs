//! The tower in plain f32 on the CPU: slow, written from the model's formulas
//! and not from the kernels, which the tests check against it.

use super::dimensions::{NEMOCHONK, PATCH_COLUMNS};
use crate::reference::rms_norm;
use crate::vision::reference::{Dense, attend, gelu, sum};
use crate::vision::{CHANNELS, PatchGrid};

const HIDDEN: usize = NEMOCHONK.hidden as usize;
const HEAD: usize = NEMOCHONK.head as usize;
/// Pairs of a head's values, half of which turn with each side of the picture.
const PAIRS: usize = HEAD / 2;
const MERGE: usize = NEMOCHONK.merge as usize;

/// The row and the column of the picture of each patch.
fn order(grid: PatchGrid) -> impl Iterator<Item = (usize, usize)> {
    let (height, width) = (grid.height() as usize, grid.width() as usize);
    (0..height).flat_map(move |row| (0..width).map(move |column| (row, column)))
}

/// A row for each patch: its pixels, given from 0 to 255, less the mean of
/// their colour over its deviation, colour by colour; zeros after them.
pub fn patches(pixels: &[f32], grid: PatchGrid) -> Vec<f32> {
    let (side, colours) = (NEMOCHONK.patch as usize, CHANNELS as usize);
    let width = grid.width() as usize * side;
    let rows = order(grid).flat_map(|(row, column)| {
        let mut values = Vec::with_capacity(PATCH_COLUMNS as usize);
        for colour in 0..colours {
            let (mean, deviation) = (NEMOCHONK.mean[colour], NEMOCHONK.deviation[colour]);
            for (y, x) in (0..side * side).map(|at| (at / side, at % side)) {
                let at = (row * side + y) * width + column * side + x;
                values.push((pixels[at * colours + colour] / 255.0 - mean) / deviation);
            }
        }
        values.resize(PATCH_COLUMNS as usize, 0.0);
        values
    });
    rows.collect()
}

/// The cosine and sine that each pair of a patch's heads turns by. The
/// frequencies of a whole head go by turns to the row and to the column: the
/// row's are those of the first half of the pairs.
pub fn rotations(grid: PatchGrid) -> Vec<[f32; 2]> {
    let turn = |place: usize, frequency: usize| {
        let exponent = 2.0 * frequency as f64 / HEAD as f64;
        let angle = place as f64 * f64::from(NEMOCHONK.rope_theta).powf(-exponent);
        [angle.cos() as f32, angle.sin() as f32]
    };
    let of_side = |place, first| {
        (first..PAIRS)
            .step_by(2)
            .map(move |frequency| turn(place, frequency))
    };
    let turned = order(grid).flat_map(|(row, column)| of_side(row, 0).chain(of_side(column, 1)));
    turned.collect()
}

/// Rows of queries or keys, each head's pairs of neighbours turned by its
/// patch's rotations.
pub fn rotate(rows: &[f32], rotations: &[[f32; 2]]) -> Vec<f32> {
    let patches = rows.as_chunks::<HIDDEN>().0.iter();
    let turned = patches
        .zip(rotations.as_chunks::<PAIRS>().0)
        .flat_map(|(row, turns)| {
            let pairs = row.as_chunks::<2>().0.iter().zip(turns.iter().cycle());
            pairs.flat_map(|(&[x, y], &[cosine, sine])| {
                [x * cosine - y * sine, y * cosine + x * sine]
            })
        });
    turned.collect()
}

/// The SiLU of the first half of each row by the second.
pub fn gated(halves: &[f32], width: usize) -> Vec<f32> {
    let silu = |x: f32| x / (1.0 + (-x).exp());
    let rows = halves.chunks_exact(2 * width).flat_map(|row| {
        let (gate, up) = row.split_at(width);
        gate.iter().zip(up).map(move |(&g, &u)| silu(g) * u)
    });
    rows.collect()
}

/// A row for each square of patches: the four values of a channel after each
/// other, channel by channel.
pub fn merge(rows: &[f32], grid: PatchGrid) -> Vec<f32> {
    let width = grid.width() as usize;
    let squares = order(grid).filter(|(row, column)| row % MERGE == 0 && column % MERGE == 0);
    let merged = squares.flat_map(|(top, left)| {
        (0..HIDDEN).flat_map(move |channel| {
            let places = [(0, 0), (0, 1), (1, 0), (1, 1)];
            places.map(|(y, x)| rows[((top + y) * width + left + x) * HIDDEN + channel])
        })
    });
    merged.collect()
}

/// The rows of the squares, with `line_break` between two of the picture's.
pub fn with_breaks(rows: &[f32], line_break: &[f32], grid: PatchGrid) -> Vec<f32> {
    let lines = rows.chunks_exact(grid.token_columns() as usize * line_break.len());
    lines.collect::<Vec<_>>().join(line_break)
}

pub struct Block {
    pub attention_norm: Vec<f32>,
    pub query: Dense,
    pub key: Dense,
    pub value: Dense,
    pub output: Dense,
    pub mlp_norm: Vec<f32>,
    /// The gate's outputs, then those it lets through.
    pub gate_up: Dense,
    pub down: Dense,
}

/// Rows over their root mean square, by the weight.
fn normalized(rows: &[f32], weight: &[f32]) -> Vec<f32> {
    rms_norm(rows, weight, f64::from(NEMOCHONK.norm_epsilon))
}

impl Block {
    /// The rows `hidden` after the block, in which all see each other.
    pub fn apply(&self, hidden: &[f32], rotations: &[[f32; 2]]) -> Vec<f32> {
        let rows = normalized(hidden, &self.attention_norm);
        let [queries, keys] =
            [&self.query, &self.key].map(|part| rotate(&part.project(&rows), rotations));
        let read = attend::<HIDDEN, HEAD>(&queries, &keys, &self.value.project(&rows));
        let read: Vec<f32> = read.into_iter().map(|(value, _)| value).collect();
        let hidden = sum(hidden, &self.output.project(&read));
        let halves = self.gate_up.project(&normalized(&hidden, &self.mlp_norm));
        let active = gated(&halves, NEMOCHONK.mlp as usize);
        sum(&hidden, &self.down.project(&active))
    }
}

/// What comes before the blocks and after them.
pub struct Ends {
    pub patch: Dense,
    pub input_norm: Vec<f32>,
    pub merger_norm: Vec<f32>,
    pub projector: [Dense; 3],
    pub line_break: Vec<f32>,
}

impl Ends {
    /// The rows the first block takes.
    pub fn start(&self, pixels: &[f32], grid: PatchGrid) -> Vec<f32> {
        let embedded = self.patch.project(&patches(pixels, grid));
        normalized(&embedded, &self.input_norm)
    }

    /// The text model's rows of what the last block left.
    pub fn finish(&self, hidden: &[f32], grid: PatchGrid) -> Vec<f32> {
        let [joined, up, down] = &self.projector;
        let rows = normalized(hidden, &self.merger_norm);
        let rows = up.project(&joined.project(&merge(&rows, grid)));
        let active: Vec<f32> = rows.into_iter().map(gelu).collect();
        with_breaks(&down.project(&active), &self.line_break, grid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_patch_turns_by_its_row_and_then_by_its_column() {
        let grid = PatchGrid::new(4, 6).unwrap();
        let turns = rotations(grid);
        assert_eq!(turns.len(), 24 * PAIRS);
        assert!(turns[..PAIRS].iter().all(|&turn| turn == [1.0, 0.0]));
        // One to the right, then one down.
        let (right, down) = (&turns[PAIRS..][..PAIRS], &turns[6 * PAIRS..][..PAIRS]);
        let close = |a: f32, b: f64| assert!((a - b as f32).abs() < 1e-6, "{a} {b}");
        assert_eq!(right[0], [1.0, 0.0]);
        close(right[PAIRS / 2][1], 1e4f64.powf(-2.0 / 128.0).sin());
        close(down[0][1], 1f64.sin());
        close(down[1][1], 1e4f64.powf(-4.0 / 128.0).sin());
        assert_eq!(down[PAIRS / 2], [1.0, 0.0]);
    }

    #[test]
    fn a_squares_values_lie_channel_by_channel() {
        let grid = PatchGrid::new(4, 4).unwrap();
        let rows: Vec<f32> = (0..16)
            .flat_map(|patch| (0..HIDDEN).map(move |c| (patch * 10_000 + c) as f32))
            .collect();
        let merged = merge(&rows, grid);
        assert_eq!(merged.len(), rows.len());
        // The second square of the first two rows.
        let square = &merged[4 * HIDDEN..];
        assert_eq!(
            square[..5],
            [20_000.0, 30_000.0, 60_000.0, 70_000.0, 20_001.0]
        );
    }

    #[test]
    fn a_break_stands_between_the_pictures_rows() {
        let grid = PatchGrid::new(4, 4).unwrap();
        let rows = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(with_breaks(&rows, &[9.0], grid), [1.0, 2.0, 9.0, 3.0, 4.0]);
    }

    #[test]
    fn a_closed_gate_lets_nothing_through() {
        let rows = gated(&[-200.0, 0.0, 200.0, 3.0, 5.0, 7.0], 3);
        assert_eq!(rows, [0.0, 0.0, 1400.0]);
    }
}
