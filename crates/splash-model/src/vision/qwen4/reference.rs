//! The tower in plain f32 on the CPU: slow, written from the model's formulas
//! and not from the kernels, which the tests check against it.

use super::dimensions::QWEN4;
use crate::vision::reference::{Dense, LayerNorm, attend, gelu, gelu_tanh, sum};
use crate::vision::{CHANNELS, PatchGrid};

const HIDDEN: usize = QWEN4.hidden as usize;
const HEAD: usize = QWEN4.head as usize;
/// Pairs of a head's values that turn with one side of the picture.
const AXIS_PAIRS: usize = HEAD / 4;
/// Side of the table of positions.
const TABLE: usize = QWEN4.table as usize;
const EPSILON: f32 = QWEN4.norm_epsilon;

/// The row and the column of the picture of each patch: the four of a merged
/// square after each other, the squares row by row.
pub fn order(grid: PatchGrid) -> impl Iterator<Item = (u32, u32)> {
    let starts = |length: u32| (0..length).step_by(QWEN4.merge as usize);
    let squares = starts(grid.height())
        .flat_map(move |top| starts(grid.width()).map(move |left| (top, left)));
    squares
        .flat_map(|(top, left)| [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(y, x)| (top + y, left + x)))
}

/// A row for each patch: its pixels from -1 to 1, colour by colour, those of
/// each twice, one frame after another.
pub fn patches(pixels: &[u8], grid: PatchGrid) -> Vec<f32> {
    let (side, colours) = (QWEN4.patch as usize, CHANNELS as usize);
    let width = grid.width() as usize * side;
    let mut rows = Vec::with_capacity(grid.patches() as usize * QWEN4.patch_values() as usize);
    for (row, column) in order(grid) {
        let (top, left) = (row as usize * side, column as usize * side);
        for colour in 0..colours {
            for _frame in 0..QWEN4.frames {
                for (y, x) in (0..side * side).map(|at| (top + at / side, left + at % side)) {
                    let pixel = pixels[(y * width + x) * colours + colour];
                    rows.push(f32::from(pixel) / 127.5 - 1.0);
                }
            }
        }
    }
    rows
}

/// The two cells of the table that patch `index` of a side of `length` lies
/// between, each by its share: the first patch is on the first cell and the
/// last on the last.
fn cells(index: u32, length: u32) -> [(usize, f64); 2] {
    let last = (TABLE - 1) as f64;
    let at = f64::from(index) * last / f64::from(length - 1);
    let below = at.floor();
    let next = (below + 1.0).min(last);
    [
        (below as usize, below + 1.0 - at),
        (next as usize, at - below),
    ]
}

/// Each patch's position: the learned table stretched over the picture.
pub fn positions(table: &[f32], grid: PatchGrid) -> Vec<f32> {
    let rows = order(grid).flat_map(|(row, column)| {
        let mut position = vec![0f64; HIDDEN];
        for (table_row, by_row) in cells(row, grid.height()) {
            for (table_column, by_column) in cells(column, grid.width()) {
                let learned = &table[(table_row * TABLE + table_column) * HIDDEN..][..HIDDEN];
                for (sum, &value) in position.iter_mut().zip(learned) {
                    *sum += by_row * by_column * f64::from(value);
                }
            }
        }
        position.into_iter().map(|value| value as f32)
    });
    rows.collect()
}

/// The cosine and sine that each pair of a patch's heads turns by: the first
/// half of the pairs by its row, the others by its column.
pub fn rotations(grid: PatchGrid) -> Vec<[f32; 2]> {
    let turns = |place: u32| {
        (0..AXIS_PAIRS).map(move |pair| {
            let exponent = pair as f64 / AXIS_PAIRS as f64;
            let angle = f64::from(place) * f64::from(QWEN4.rope_theta).powf(-exponent);
            [angle.cos() as f32, angle.sin() as f32]
        })
    };
    let turned = order(grid).flat_map(|(row, column)| turns(row).chain(turns(column)));
    turned.collect()
}

/// Rows of queries or keys, each head's pairs turned by its patch's rotations:
/// a pair is a value of the head's first half and the same of its second.
pub fn rotate(rows: &[f32], rotations: &[[f32; 2]]) -> Vec<f32> {
    const PAIRS: usize = HEAD / 2;
    let mut turned = rows.to_vec();
    let patches = turned.as_chunks_mut::<HIDDEN>().0.iter_mut();
    for (row, turns) in patches.zip(rotations.as_chunks::<PAIRS>().0) {
        for head in row.as_chunks_mut::<HEAD>().0 {
            for (pair, &[cosine, sine]) in turns.iter().enumerate() {
                let (x, y) = (head[pair], head[pair + PAIRS]);
                head[pair] = x * cosine - y * sine;
                head[pair + PAIRS] = y * cosine + x * sine;
            }
        }
    }
    turned
}

pub struct Block {
    pub attention_norm: LayerNorm,
    /// The queries' outputs, then the keys' and the values'.
    pub query_key_value: Dense,
    pub output: Dense,
    pub mlp_norm: LayerNorm,
    pub up: Dense,
    pub down: Dense,
}

impl Block {
    /// The rows `hidden` after the block, in which all see each other.
    pub fn apply(&self, hidden: &[f32], rotations: &[[f32; 2]]) -> Vec<f32> {
        let rows = self.attention_norm.of(hidden, EPSILON);
        let all = self.query_key_value.project(&rows);
        let [queries, keys, values] = [0, 1, 2].map(|part| -> Vec<f32> {
            let parts = all.as_chunks::<HIDDEN>().0.iter();
            parts.skip(part).step_by(3).flatten().copied().collect()
        });
        let [queries, keys] = [queries, keys].map(|rows| rotate(&rows, rotations));
        let read = attend::<HIDDEN, HEAD>(&queries, &keys, &values);
        let read: Vec<f32> = read.into_iter().map(|(value, _)| value).collect();
        let hidden = sum(hidden, &self.output.project(&read));
        let up = self.up.project(&self.mlp_norm.of(&hidden, EPSILON));
        let active: Vec<f32> = up.into_iter().map(gelu_tanh).collect();
        sum(&hidden, &self.down.project(&active))
    }
}

/// What comes before the blocks and after them.
pub struct Ends {
    pub patch: Dense,
    pub positions: Vec<f32>,
    pub output_norm: LayerNorm,
    pub projector: [Dense; 2],
}

impl Ends {
    /// The rows the first block takes.
    pub fn start(&self, pixels: &[u8], grid: PatchGrid) -> Vec<f32> {
        let embedded = self.patch.project(&patches(pixels, grid));
        sum(&embedded, &positions(&self.positions, grid))
    }

    /// The text model's rows of what the last block left: the four patches of a
    /// square are one row as they lie.
    pub fn finish(&self, hidden: &[f32]) -> Vec<f32> {
        let [up, down] = &self.projector;
        let merged = self.output_norm.of(hidden, EPSILON);
        let active: Vec<f32> = up.project(&merged).into_iter().map(gelu).collect();
        down.project(&active)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_squares_patches_follow_each_other() {
        let grid = PatchGrid::new(4, 6).unwrap();
        let order: Vec<_> = order(grid).collect();
        assert_eq!(order.len(), 24);
        assert_eq!(order[..5], [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2)]);
        assert_eq!(order[12..14], [(2, 0), (2, 1)]);
        assert_eq!(order[23], (3, 5));
    }

    #[test]
    fn the_pictures_corners_are_the_tables() {
        let table: Vec<f32> = (0..TABLE * TABLE * HIDDEN)
            .map(|at| (at % 9973) as f32)
            .collect();
        let of_cell = |row: usize, column: usize| table[(row * TABLE + column) * HIDDEN + 5];
        for side in [2, 48, 64] {
            let found = positions(&table, PatchGrid::new(side, side).unwrap());
            assert_eq!(found[5], of_cell(0, 0));
            assert_eq!(found[found.len() - HIDDEN + 5], of_cell(47, 47));
        }
        // A side as long as the table is the table.
        let whole = positions(&table, PatchGrid::new(48, 48).unwrap());
        assert_eq!(whole[2 * HIDDEN + 5], of_cell(1, 0));
    }

    #[test]
    fn a_turned_head_keeps_its_length() {
        let grid = PatchGrid::new(2, 34).unwrap();
        let turns = rotations(grid);
        assert_eq!(turns.len(), grid.patches() as usize * HEAD / 2);
        assert!(turns[..HEAD / 2].iter().all(|&turn| turn == [1.0, 0.0]));
        // The second patch is one to the right of the first: only the second
        // half of its pairs turn.
        let second = &turns[HEAD / 2..HEAD];
        assert_eq!(second[0], [1.0, 0.0]);
        assert!((second[AXIS_PAIRS][1] - 1f32.sin()).abs() < 1e-6);
        let row: Vec<f32> = (0..HIDDEN).map(|at| at as f32 - 500.0).collect();
        let turned = rotate(&row, second);
        for (before, after) in row.chunks(HEAD).zip(turned.chunks(HEAD)) {
            for pair in 0..HEAD / 2 {
                let length = |head: &[f32]| head[pair].hypot(head[pair + HEAD / 2]);
                assert!((length(before) - length(after)).abs() < 1e-2);
            }
        }
    }
}
