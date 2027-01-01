//! The tower in plain f32 on the CPU: slow, written from the model's formulas
//! and not from the kernels, which the tests check against it.

use super::dimensions::{MUSE_GLIMMER, PATCH_COLUMNS};
use crate::vision::reference::{Dense, LayerNorm, attend, gelu, sum};
use crate::vision::{CHANNELS, PatchGrid, Window};

const HIDDEN: usize = MUSE_GLIMMER.hidden as usize;
const HEAD: usize = MUSE_GLIMMER.head as usize;
/// Pairs of a head's values that turn with one side of the picture.
const AXIS_PAIRS: usize = HEAD / 4;
/// Side of the table of positions.
const TABLE: u32 = MUSE_GLIMMER.window;
const EPSILON: f32 = MUSE_GLIMMER.norm_epsilon;
const MERGE: usize = MUSE_GLIMMER.merge as usize;

/// Rows of [`PATCH_COLUMNS`]: a patch's pixels from -1 to 1, colour by
/// colour, those of each twice, one frame after another.
pub fn patches(pixels: &[u8], grid: PatchGrid) -> Vec<f32> {
    let (side, colours) = (MUSE_GLIMMER.patch as usize, CHANNELS as usize);
    let width = grid.width() as usize * side;
    let rows = grid.positions().flat_map(|(row, column)| {
        let (top, left) = (row as usize * side, column as usize * side);
        let mut patch = Vec::with_capacity(PATCH_COLUMNS as usize);
        for colour in 0..colours {
            for _frame in 0..MUSE_GLIMMER.frames {
                for (y, x) in (0..side * side).map(|at| (top + at / side, left + at % side)) {
                    let pixel = pixels[(y * width + x) * colours + colour];
                    patch.push(f32::from(pixel) / 127.5 - 1.0);
                }
            }
        }
        patch.resize(PATCH_COLUMNS as usize, 0.0);
        patch
    });
    rows.collect()
}

/// The cells of the table that patch `index` of a side of `length` lies
/// between, each by its share; none outside of the table.
fn cells(index: u32, length: u32) -> impl Iterator<Item = (usize, f64)> {
    let scale = f64::from(TABLE) / f64::from(length);
    let at = (f64::from(index) + 0.5) * scale - 0.5;
    let below = at.floor();
    let shares = [(below, below + 1.0 - at), (below + 1.0, at - below)];
    let inside = |&(cell, _): &(f64, f64)| (0.0..f64::from(TABLE)).contains(&cell);
    let inside = shares.into_iter().filter(inside);
    inside.map(|(cell, share)| (cell as usize, share))
}

/// Each patch's position: the learned table stretched over the picture.
pub fn positions(table: &[f32], grid: PatchGrid) -> Vec<f32> {
    let rows = grid.positions().flat_map(|(row, column)| {
        let mut position = vec![0f64; HIDDEN];
        for (table_row, by_row) in cells(row, grid.height()) {
            for (table_column, by_column) in cells(column, grid.width()) {
                let cell = table_row * TABLE as usize + table_column;
                let learned = &table[cell * HIDDEN..][..HIDDEN];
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
/// half of the pairs by its column, the others by its row, counted from one.
pub fn rotations(grid: PatchGrid) -> Vec<[f32; 2]> {
    let turns = |place: u32| {
        (0..AXIS_PAIRS).map(move |pair| {
            let exponent = pair as f64 / AXIS_PAIRS as f64;
            let angle = f64::from(place + 1) * f64::from(MUSE_GLIMMER.rope_theta).powf(-exponent);
            [angle.cos() as f32, angle.sin() as f32]
        })
    };
    let patches = grid.positions();
    let turned = patches.flat_map(|(row, column)| turns(column).chain(turns(row)));
    turned.collect()
}

/// Rows of queries or keys, each head's pairs turned by its patch's rotations.
pub fn rotate(rows: &[f32], rotations: &[[f32; 2]]) -> Vec<f32> {
    let rows = rows.as_chunks::<HIDDEN>().0.iter();
    let patches = rows.zip(rotations.as_chunks::<{ HEAD / 2 }>().0);
    let pairs = patches.flat_map(|(row, turns)| {
        let turns = turns.iter().cycle();
        row.as_chunks::<2>().0.iter().zip(turns)
    });
    let turned =
        pairs.flat_map(|(&[x, y], &[cosine, sine])| [x * cosine - y * sine, y * cosine + x * sine]);
    turned.collect()
}

/// The rows of each square of patches as one, the squares row by row: of each
/// column, the values of the square's patches.
pub fn merge(rows: &[f32], grid: PatchGrid) -> Vec<f32> {
    let wide = grid.width() as usize / MERGE;
    let columns = HIDDEN * MERGE * MERGE;
    let mut merged = vec![0.0; rows.len()];
    let patches = rows.as_chunks::<HIDDEN>().0.iter();
    for (patch, (row, column)) in patches.zip(grid.positions()) {
        let (row, column) = (row as usize, column as usize);
        let square = row / MERGE * wide + column / MERGE;
        let place = row % MERGE * MERGE + column % MERGE;
        let to = &mut merged[square * columns..][..columns];
        let squares = to.as_chunks_mut::<{ MERGE * MERGE }>().0.iter_mut();
        for (values, &value) in squares.zip(patch) {
            values[place] = value;
        }
    }
    merged
}

pub struct Block {
    pub attention_norm: LayerNorm,
    pub query: Dense,
    pub key: Dense,
    pub value: Dense,
    pub output: Dense,
    pub mlp_norm: LayerNorm,
    pub up: Dense,
    pub down: Dense,
}

impl Block {
    /// The rows `hidden` after the block, in which those of each window see
    /// each other.
    pub fn apply(&self, hidden: &[f32], windows: &[Window], rotations: &[[f32; 2]]) -> Vec<f32> {
        let rows = self.attention_norm.of(hidden, EPSILON);
        let queries = rotate(&self.query.project(&rows), rotations);
        let keys = rotate(&self.key.project(&rows), rotations);
        let values = self.value.project(&rows);
        let mut read = Vec::with_capacity(hidden.len());
        for window in windows {
            let of = |rows: &'_ [f32]| {
                let first = window.first as usize * HIDDEN;
                rows[first..first + window.rows as usize * HIDDEN].to_vec()
            };
            read.extend(attend::<HIDDEN, HEAD>(
                &of(&queries),
                &of(&keys),
                &of(&values),
            ));
        }
        let read: Vec<f32> = read.into_iter().map(|(value, _)| value).collect();
        let hidden = sum(hidden, &self.output.project(&read));
        let up = self.up.project(&self.mlp_norm.of(&hidden, EPSILON));
        let active: Vec<f32> = up.into_iter().map(gelu).collect();
        sum(&hidden, &self.down.project(&active))
    }
}

/// What comes before the blocks and after them.
pub struct Ends {
    pub patch: Dense,
    pub positions: Vec<f32>,
    pub input_norm: LayerNorm,
    pub output_norm: LayerNorm,
    pub projector: [Dense; 3],
}

impl Ends {
    /// The rows the first block takes.
    pub fn start(&self, pixels: &[u8], grid: PatchGrid) -> Vec<f32> {
        let embedded = self.patch.project(&patches(pixels, grid));
        self.input_norm
            .of(&sum(&embedded, &positions(&self.positions, grid)), EPSILON)
    }

    /// The text model's rows of what the last block left.
    pub fn finish(&self, hidden: &[f32], grid: PatchGrid) -> Vec<f32> {
        let [up, middle, down] = &self.projector;
        let active = |rows: Vec<f32>| -> Vec<f32> { rows.into_iter().map(gelu).collect() };
        let merged = merge(&self.output_norm.of(hidden, EPSILON), grid);
        down.project(&active(middle.project(&active(up.project(&merged)))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_of_the_pictures_size_is_its_positions() {
        let table: Vec<f32> = (0..1024 * HIDDEN).map(|i| (i % 9973) as f32).collect();
        let whole = PatchGrid::new(32, 32).unwrap();
        assert!(positions(&table, whole) == table);
        // Twice as fine: a corner is past the centre of the table's.
        let fine = positions(&table, PatchGrid::new(64, 64).unwrap());
        assert_eq!(fine[5], 0.75 * 0.75 * table[5]);
        // Half as fine: a patch is the mean of four cells.
        let coarse = positions(&table, PatchGrid::new(16, 16).unwrap());
        let four = [0, 1, 32, 33].map(|cell| table[cell * HIDDEN + 5]);
        assert_eq!(coarse[5], four.iter().sum::<f32>() / 4.0);
    }

    #[test]
    fn a_turned_head_keeps_its_length() {
        let grid = PatchGrid::new(2, 34).unwrap();
        let turns = rotations(grid);
        assert_eq!(turns.len(), grid.patches() as usize * HEAD / 2);
        // The first patch: a turn of one for the first pair of each side.
        let one = [1f32.cos(), 1f32.sin()];
        for pair in [0, AXIS_PAIRS] {
            let near = turns[pair]
                .iter()
                .zip(one)
                .all(|(x, y)| (x - y).abs() < 1e-6);
            assert!(near, "{:?}", turns[pair]);
        }
        let row: Vec<f32> = (0..HIDDEN).map(|i| i as f32 - 700.0).collect();
        let turned = rotate(&row, &turns[..HEAD / 2]);
        for (x, y) in row.chunks(2).zip(turned.chunks(2)) {
            let length = |pair: &[f32]| pair[0].hypot(pair[1]);
            assert!((length(x) / length(y) - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn a_query_reads_the_row_whose_key_it_matches() {
        let mut keys = vec![0.0; 3 * HIDDEN];
        let mut values = vec![1.0; 3 * HIDDEN];
        // The second head looks for the last row, the others for none.
        keys[2 * HIDDEN + HEAD] = 1000.0;
        values[2 * HIDDEN..].fill(4.0);
        let mut query = vec![0.0; HIDDEN];
        query[HEAD] = 1.0;
        let read = attend::<HIDDEN, HEAD>(&query, &keys, &values);
        assert_eq!(read[HEAD], (4.0, 4.0));
        assert_eq!(read[0], (2.0, 2.0));
    }

    #[test]
    fn a_merged_square_holds_its_patches_column_by_column() {
        let grid = PatchGrid::new(4, 34).unwrap();
        // Each patch by its place in the picture.
        let of_patch = |(row, column): (u32, u32)| (row * 100 + column) as f32;
        let rows: Vec<f32> = grid
            .positions()
            .flat_map(|position| vec![of_patch(position); HIDDEN])
            .collect();
        let merged = merge(&rows, grid);
        let square = |at: usize| &merged[at * HIDDEN * 4 + 8..][..4];
        assert_eq!(square(0), [0.0, 1.0, 100.0, 101.0]);
        assert_eq!(square(16), [32.0, 33.0, 132.0, 133.0]);
        assert_eq!(square(17), [200.0, 201.0, 300.0, 301.0]);
    }
}
