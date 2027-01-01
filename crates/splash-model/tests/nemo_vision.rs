//! NemoChonk's vision tower: its own operations against the CPU reference and,
//! on the real weights, its rows against those of the same reference. No engine
//! here that runs the model sees pictures.
//!
//! Run, with no other model in memory (5 min): `SPLASH_RUST_NEMO_MMPROJ=<path> cargo test -p splash-model --release --test nemo_vision -- --include-ignored --nocapture --test-threads=1`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::time::Instant;

use common::rows::{noise, run};
use common::vision::{Distance, check_sizes, encode_twice, picture};
use common::{BF16_ERROR, SUM_ERROR, assert_close, read_bf16, stored, to_bf16};
use splash_gguf::GgufFile;
use splash_metal::{Buffer, Device};
use splash_model::float::bf16_round;
use splash_model::ops::{
    HeadRows, RowsAt, attend_heads, break_rows, gate_rows, raster_merge, raster_patch_rows,
    raster_turn_heads,
};
use splash_model::vision::nemochonk::dimensions::{NEMOCHONK, PATCH_COLUMNS};
use splash_model::vision::nemochonk::reference::{self, Block, Ends};
use splash_model::vision::nemochonk::turns;
use splash_model::vision::reference::Dense;
use splash_model::vision::{PatchGrid, VisionTower};

const HIDDEN: usize = NEMOCHONK.hidden as usize;
const HEAD: usize = NEMOCHONK.head as usize;
const MLP: usize = NEMOCHONK.mlp as usize;
const OUTPUT: u32 = NEMOCHONK.output;
/// Upstream's bars for its Qwen tower, set for this one before it ran.
const BARS: [f64; 2] = [0.03, 0.15];

fn grids() -> [PatchGrid; 3] {
    [(2, 2), (6, 34), (40, 26)].map(|(height, width)| PatchGrid::new(height, width).unwrap())
}

/// Values that bf16 represents.
fn rounded(count: usize, seed: u64) -> Vec<f32> {
    let values = noise(count, seed, 3.0).into_iter();
    values.map(bf16_round).collect()
}

fn bf16_of(device: &Device, values: &[f32]) -> Buffer {
    device.buffer_with(&to_bf16(values)).unwrap()
}

/// A buffer of `count` values that are no numbers.
fn no_bf16(device: &Device, count: usize) -> Buffer {
    device.buffer_with(&vec![0x7FC0u16; count]).unwrap()
}

#[test]
fn patches_are_the_pictures_pixels_row_by_row() {
    let device = Device::new().unwrap();
    for grid in grids() {
        let pixels = noise(grid.pixel_bytes(NEMOCHONK.patch), 5, 128.0);
        let pixels: Vec<f32> = pixels.into_iter().map(|x| x + 128.0).collect();
        let given = device.buffer_with(&pixels).unwrap();
        let rows = no_bf16(&device, (grid.patches() * PATCH_COLUMNS) as usize);
        run(&device, |graph| {
            raster_patch_rows(graph, grid, &given, &rows);
        });
        let wanted = reference::patches(&pixels, grid);
        assert_close("patches", &read_bf16(&rows), &wanted, BF16_ERROR, 1e-6);
    }
}

#[test]
fn queries_and_keys_turn_by_their_patches_places() {
    let device = Device::new().unwrap();
    for grid in grids() {
        let rows = rounded(grid.patches() as usize * 2 * HIDDEN, 9);
        let turned = device.buffer_with(&rows).unwrap();
        let places = grid.height().max(grid.width());
        let table = turns(places, NEMOCHONK.rope_theta);
        let table = device.buffer_with(table.as_flattened()).unwrap();
        run(&device, |graph| {
            raster_turn_heads(graph, grid, &turned, &table);
        });
        let turned: Vec<f32> = turned.read().unwrap();
        // The queries of a patch and its keys.
        for half in 0..2 {
            let of = |rows: &[f32]| -> Vec<f32> {
                let halves = rows.as_chunks::<HIDDEN>().0.iter();
                halves.skip(half).step_by(2).flatten().copied().collect()
            };
            let wanted = reference::rotate(&of(&rows), &reference::rotations(grid));
            assert_close("turned", &of(&turned), &wanted, 1e-6, 1e-5);
        }
    }
}

#[test]
fn the_gate_lets_through_what_its_silu_says() {
    const ROWS: usize = 3;
    let device = Device::new().unwrap();
    let mut halves = rounded(ROWS * 2 * MLP, 11);
    halves[..3].copy_from_slice(&[-1e4, 0.0, 1e4]);
    let given = bf16_of(&device, &halves);
    let product = no_bf16(&device, ROWS * MLP);
    run(&device, |graph| {
        gate_rows(graph, ROWS as u32, &given, &product);
    });
    let wanted = reference::gated(&halves, MLP);
    assert_close("gated", &read_bf16(&product), &wanted, BF16_ERROR, 1e-5);
}

#[test]
fn a_squares_patches_become_one_row_and_breaks_part_the_pictures() {
    let device = Device::new().unwrap();
    for grid in grids() {
        let rows = rounded(grid.patches() as usize * HIDDEN, 15);
        let given = bf16_of(&device, &rows);
        let merged = no_bf16(&device, rows.len());
        let squares = rounded((grid.squares() * OUTPUT) as usize, 17);
        let line_break = rounded(OUTPUT as usize, 19);
        let [of_squares, of_break] = [&squares, &line_break].map(|rows| bf16_of(&device, rows));
        let broken = no_bf16(&device, (grid.with_breaks().tokens() * OUTPUT) as usize);
        run(&device, |graph| {
            raster_merge(graph, grid, &given, &merged);
            break_rows(graph, grid, &of_squares, &of_break, &broken);
        });
        assert!(
            read_bf16(&merged) == reference::merge(&rows, grid),
            "{grid:?}"
        );
        let wanted = reference::with_breaks(&squares, &line_break, grid);
        assert!(read_bf16(&broken) == wanted, "{grid:?}");
    }
}

/// What a row of queries reads of all of `values`, with the sum of the
/// magnitudes of its terms, as the kernel does it: by blocks of 32 keys, whose
/// probabilities, over the largest until then, are rounded to bf16 but for
/// their sum. A row of `query_key` has the keys in its second half.
fn attend_rounded(query: &[f32], query_key: &[f32], values: &[f32]) -> Vec<(f32, f32)> {
    let rows = values.len() / HIDDEN;
    let read = query
        .as_chunks::<HEAD>()
        .0
        .iter()
        .enumerate()
        .flat_map(|(head, query)| {
            let score = |row: usize| {
                let key = &query_key[(row * 2 + 1) * HIDDEN + head * HEAD..][..HEAD];
                let terms = query.iter().zip(key);
                let sum: f64 = terms.map(|(&q, &k)| f64::from(q) * f64::from(k)).sum();
                sum / (HEAD as f64).sqrt()
            };
            let scores: Vec<f64> = (0..rows).map(score).collect();
            let (mut most, mut total) = (f64::NEG_INFINITY, 0.0);
            let mut sums = [(0f64, 0f64); HEAD];
            for (block, scores) in scores.chunks(32).enumerate() {
                let next = scores.iter().copied().fold(most, f64::max);
                let scale = (most - next).exp();
                most = next;
                total *= scale;
                sums = sums.map(|(sum, magnitude)| (sum * scale, magnitude * scale));
                for (at, score) in scores.iter().enumerate() {
                    let probability = (score - most).exp();
                    total += probability;
                    let rounded = f64::from(bf16_round(probability as f32));
                    let row = &values[(block * 32 + at) * HIDDEN + head * HEAD..][..HEAD];
                    for (sum, &value) in sums.iter_mut().zip(row) {
                        let term = rounded * f64::from(value);
                        *sum = (sum.0 + term, sum.1 + term.abs());
                    }
                }
            }
            sums.map(|(sum, magnitude)| ((sum / total) as f32, (magnitude / total) as f32))
        });
    read.collect()
}

/// The attention of the other towers, by heads of 128 values.
#[test]
fn heads_read_the_values_of_all_rows() {
    let device = Device::new().unwrap();
    for rows in [4usize, 63, 1100] {
        let held = rows.next_multiple_of(32);
        let query_key = noise(held * 2 * HIDDEN, 31, 3.0);
        let values = rounded(held * HIDDEN, 33);
        let given = [
            device.buffer_with(&query_key).unwrap(),
            bf16_of(&device, &values),
        ];
        let output = no_bf16(&device, rows * HIDDEN);
        let hidden = NEMOCHONK.hidden;
        let at = |buffer, stride, column| RowsAt {
            buffer,
            row: 0,
            stride,
            column,
        };
        let heads = HeadRows {
            head: NEMOCHONK.head,
            head_strides: [NEMOCHONK.head; 4],
            queries: at(&given[0], 2 * hidden, 0),
            keys: at(&given[0], 2 * hidden, hidden),
            values: at(&given[1], hidden, 0),
            output: at(&output, hidden, 0),
        };
        run(&device, |graph| {
            attend_heads(graph, heads, rows as u32, 0..NEMOCHONK.heads).unwrap();
        });
        let read = read_bf16(&output);
        for row in [0, rows / 2, rows - 1] {
            let query = &query_key[row * 2 * HIDDEN..][..HIDDEN];
            let wanted = attend_rounded(query, &query_key, &values[..rows * HIDDEN]);
            let got = &read[row * HIDDEN..][..HIDDEN];
            for (column, (got, (value, magnitude))) in got.iter().zip(wanted).enumerate() {
                // A probability next to a tie may be rounded the other way.
                let allowed = value.abs() * BF16_ERROR + magnitude * (1.0 / 512.0 + SUM_ERROR);
                assert!(
                    (got - value).abs() <= allowed,
                    "{rows} rows: row {row}, column {column} is {got}, wanted {value} ± {allowed}"
                );
            }
        }
    }
}

fn open() -> GgufFile {
    let path = std::env::var("SPLASH_RUST_NEMO_MMPROJ").expect("set SPLASH_RUST_NEMO_MMPROJ");
    GgufFile::open(path).expect("the projector opens")
}

/// The fp32 pixels of [`picture`], as the tower takes them.
fn pixels(grid: PatchGrid) -> Vec<f32> {
    let bytes = picture(grid, NEMOCHONK.patch).into_iter();
    bytes.map(f32::from).collect()
}

fn as_bytes(pixels: &[f32]) -> Vec<u8> {
    pixels
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The tower on the CPU, which holds the values of one block at a time.
struct Reference<'a>(&'a GgufFile);

impl Reference<'_> {
    fn values(&self, name: &str, columns: usize, rows: usize) -> Vec<f32> {
        stored(self.0, &format!("{name}.weight"), columns, 0..rows)
    }

    /// The projections `names` of the same inputs, one after another.
    fn dense(&self, names: &[&str], columns: usize, rows: usize) -> Dense {
        let matrix = names.iter().map(|name| self.values(name, columns, rows));
        Dense {
            matrix: matrix.collect::<Vec<_>>().concat(),
            bias: vec![0.0; names.len() * rows],
        }
    }

    fn block(&self, block: u32) -> Block {
        let name = |part: &str| format!("v.blk.{block}.{part}");
        let square = |part: &str| self.dense(&[&name(part)], HIDDEN, HIDDEN);
        Block {
            attention_norm: self.values(&name("ln1"), HIDDEN, 1),
            query: square("attn_q"),
            key: square("attn_k"),
            value: square("attn_v"),
            output: square("attn_out"),
            mlp_norm: self.values(&name("ln2"), HIDDEN, 1),
            gate_up: self.dense(&[&name("ffn_gate"), &name("ffn_up")], HIDDEN, MLP),
            down: self.dense(&[&name("ffn_down")], MLP, HIDDEN),
        }
    }

    fn patch(&self) -> Dense {
        let values = NEMOCHONK.patch_values() as usize;
        let stored = self.values("v.patch_embd", values, HIDDEN);
        let padding = vec![0.0; PATCH_COLUMNS as usize - values];
        let rows = stored.chunks_exact(values);
        Dense {
            matrix: rows.flat_map(|row| [row, &padding].concat()).collect(),
            bias: vec![0.0; HIDDEN],
        }
    }

    fn encode(&self, pixels: &[f32], grid: PatchGrid) -> Vec<f32> {
        let (merged, output) = (NEMOCHONK.merged() as usize, OUTPUT as usize);
        let ends = Ends {
            patch: self.patch(),
            input_norm: self.values("v.pre_ln", HIDDEN, 1),
            merger_norm: self.values("mm.input_norm", HIDDEN, 1),
            projector: [
                self.dense(&["mm.patch_merger"], merged, HIDDEN),
                self.dense(&["mm.1"], HIDDEN, output),
                self.dense(&["mm.2"], output, output),
            ],
            line_break: stored(self.0, "v.token_embd.img_break", output, 0..1),
        };
        let rotations = reference::rotations(grid);
        let mut hidden = ends.start(pixels, grid);
        for block in 0..NEMOCHONK.blocks {
            hidden = self.block(block).apply(&hidden, &rotations);
        }
        ends.finish(&hidden, grid)
    }
}

/// The CPU's rows for pictures of two shapes, one of which comes again after a
/// larger one: the same bits then.
#[test]
#[ignore = "needs SPLASH_RUST_NEMO_MMPROJ"]
fn the_tower_gives_the_references_rows() {
    let (file, device) = (open(), Device::new().unwrap());
    let tower = VisionTower::load(&device, &file).unwrap();
    let encode = |pixels: &[f32], grid| encode_twice(&device, &tower, &as_bytes(pixels), grid);
    let mut distances = Vec::new();
    let mut first = None;
    for (height, width) in [(6, 4), (8, 18)] {
        let grid = tower.grid(height, width).unwrap();
        let pixels = pixels(grid);
        let rows = encode(&pixels, grid);
        let begun = Instant::now();
        let wanted = Reference(&file).encode(&pixels, grid);
        let distance = Distance::between(&rows, &wanted, OUTPUT);
        println!("{grid:?}: {distance:?}, {:.0?} on the CPU", begun.elapsed());
        distances.push(distance);
        first.get_or_insert((pixels, grid, rows));
    }
    let (pixels, grid, rows) = first.unwrap();
    assert!(
        encode(&pixels, grid) == rows,
        "a larger picture before it changes its rows"
    );
    let [relative, worst_row] = BARS;
    for distance in distances {
        assert!(distance.within(relative, worst_row), "{distance:?}");
    }
}

#[test]
#[ignore = "needs SPLASH_RUST_NEMO_MMPROJ"]
fn a_picture_of_any_size_has_finite_rows() {
    let (file, device) = (open(), Device::new().unwrap());
    let before = device.allocated_size();
    let tower = VisionTower::load(&device, &file).unwrap();
    let loaded = device.allocated_size() - before;
    println!("{:.2} GiB", loaded as f64 / f64::from(1 << 30));
    let sizes = [(2, 2), (4, 6), (28, 28), (64, 64), (110, 110), (2, 110)];
    check_sizes(&device, &tower, &sizes, |grid| as_bytes(&pixels(grid)));
    // Without the rows of its breaks it is another family's.
    let grid = PatchGrid::new(2, 2).unwrap();
    let refused = tower.encode(&device, &as_bytes(&pixels(grid)), grid);
    println!("{}", refused.unwrap_err());
}
