//! Muse Glimmer's vision tower on its real weights: its rows against those of
//! upstream's fixture, which the model's own code made of this projector in
//! fp32, and against the CPU reference; what a picture takes.
//!
//! Run, with no other model in memory (2 min): `SPLASH_RUST_GLIMMER_MMPROJ=<path> cargo test -p splash-model --release --test vision_tower -- --ignored --nocapture --test-threads=1`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::time::{Duration, Instant};

use common::vision::Projector;
use common::{read_bf16, stored};
use splash_model::vision::dimensions::{MUSE_GLIMMER, PATCH_COLUMNS};
use splash_model::vision::reference::{self, Block, Dense, Ends, LayerNorm};
use splash_model::vision::{PatchGrid, VisionTower, Window};

const HIDDEN: usize = MUSE_GLIMMER.hidden as usize;
const OUTPUT: usize = MUSE_GLIMMER.output as usize;

/// A picture and the rows that stand for it, of `scripts/fetch-reference.sh`.
struct Fixture {
    pixels: Vec<u8>,
    grid: PatchGrid,
    rows: Vec<f32>,
}

impl Fixture {
    fn read() -> Self {
        const FOLDER: &str = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../reference/paperniuk-splash-1.9.1-m1.1",
            "/dev/tests/fixtures/vision-parity/muse-glimmer-1.5-30b"
        );
        let read = |name: &str| std::fs::read(format!("{FOLDER}/{name}")).expect(name);
        let sides = String::from_utf8(read("grid.txt")).unwrap();
        let sides: Vec<u32> = sides
            .split_whitespace()
            .map(|side| side.parse().unwrap())
            .collect();
        let rows = read("expected_fp32.bin");
        let rows = rows.as_chunks().0.iter();
        Self {
            pixels: read("pixels.bin"),
            grid: PatchGrid::new(sides[0], sides[1]).unwrap(),
            rows: rows.map(|&value| f32::from_le_bytes(value)).collect(),
        }
    }
}

/// How far rows are from the wanted ones, as upstream's test has it.
#[derive(Debug)]
struct Distance {
    /// The sum of the errors over that of the values.
    relative: f64,
    /// The norm of a row's error over the mean norm of a row, at its largest.
    worst_row: f64,
}

impl Distance {
    fn between(got: &[f32], want: &[f32]) -> Self {
        assert_eq!(got.len(), want.len());
        assert!(got.iter().all(|value| value.is_finite()));
        let errors: Vec<f32> = got.iter().zip(want).map(|(g, w)| g - w).collect();
        let sum = |values: &[f32]| values.iter().map(|&x| f64::from(x).abs()).sum::<f64>();
        let norms = |values: &[f32]| -> Vec<f64> {
            let rows = values.as_chunks::<OUTPUT>().0.iter();
            let squares = rows.map(|row| row.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>());
            squares.map(f64::sqrt).collect()
        };
        let wanted = norms(want);
        let mean = wanted.iter().sum::<f64>() / wanted.len() as f64;
        Self {
            relative: sum(&errors) / sum(want),
            worst_row: norms(&errors).into_iter().fold(0.0, f64::max) / mean,
        }
    }

    fn within(&self, relative: f64, worst_row: f64) -> bool {
        self.relative <= relative && self.worst_row <= worst_row
    }
}

/// The fixture's picture in any size: waves in red, squares in green, blue from
/// left to right.
fn picture(grid: PatchGrid) -> Vec<u8> {
    let patch = MUSE_GLIMMER.patch;
    let (height, width) = (grid.height() * patch, grid.width() * patch);
    let pixels = (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
    let colours = pixels.flat_map(|(x, y)| {
        let red = 127.5 + 120.0 * (y as f32 / 9.0).sin() * (x as f32 / 13.0).cos();
        let green = (x / 16 + y / 16) % 2 * 255;
        [red as u8, green as u8, (255 * x / (width - 1)) as u8]
    });
    colours.collect()
}

/// The tower on the CPU, which holds the values of one block at a time.
struct Reference<'a>(&'a Projector);

impl Reference<'_> {
    fn values(&self, name: &str, columns: usize, rows: usize) -> Vec<f32> {
        stored(&self.0.file, name, columns, 0..rows)
    }

    fn norm(&self, prefix: &str) -> LayerNorm {
        let part = |part| self.values(&format!("{prefix}.{part}"), HIDDEN, 1);
        LayerNorm([part("weight"), part("bias")])
    }

    fn dense(&self, prefix: &str, columns: usize, rows: usize) -> Dense {
        let bias = format!("{prefix}.bias");
        let bias = match self.0.file.tensor(&bias) {
            Some(_) => self.values(&bias, rows, 1),
            None => vec![0.0; rows],
        };
        Dense {
            matrix: self.values(&format!("{prefix}.weight"), columns, rows),
            bias,
        }
    }

    fn block(&self, block: u32) -> Block {
        let name = |part: &str| format!("v.blk.{block}.{part}");
        let mlp = MUSE_GLIMMER.mlp as usize;
        let square = |part: &str| self.dense(&name(part), HIDDEN, HIDDEN);
        Block {
            attention_norm: self.norm(&name("ln1")),
            query: square("attn_q"),
            key: square("attn_k"),
            value: square("attn_v"),
            output: square("attn_out"),
            mlp_norm: self.norm(&name("ln2")),
            up: self.dense(&name("ffn_up"), HIDDEN, mlp),
            down: self.dense(&name("ffn_down"), mlp, HIDDEN),
        }
    }

    /// The matrix of the patches, of each colour both frames in turn.
    fn patch(&self) -> Dense {
        let pixels = (MUSE_GLIMMER.patch * MUSE_GLIMMER.patch) as usize;
        let frames = ["v.patch_embd.weight", "v.patch_embd.weight.1"]
            .map(|name| self.values(name, 3 * pixels, HIDDEN));
        let mut matrix = Vec::with_capacity(HIDDEN * PATCH_COLUMNS as usize);
        for row in 0..HIDDEN {
            for colour in 0..3 {
                for frame in &frames {
                    matrix.extend(&frame[(row * 3 + colour) * pixels..][..pixels]);
                }
            }
            matrix.resize((row + 1) * PATCH_COLUMNS as usize, 0.0);
        }
        Dense {
            matrix,
            bias: vec![0.0; HIDDEN],
        }
    }

    fn encode(&self, pixels: &[u8], grid: PatchGrid) -> Vec<f32> {
        let dims = &MUSE_GLIMMER;
        let (merged, middle) = (dims.merged() as usize, dims.projector as usize);
        let cells = (dims.window * dims.window) as usize;
        let ends = Ends {
            patch: self.patch(),
            positions: self.values("v.position_embd.weight", HIDDEN, cells),
            input_norm: self.norm("v.pre_ln"),
            output_norm: self.norm("v.post_ln"),
            projector: [
                self.dense("mm.0", merged, middle),
                self.dense("mm.1", middle, middle),
                self.dense("mm.2", middle, OUTPUT),
            ],
        };
        let rotations = reference::rotations(grid);
        let windows: Vec<Window> = grid.windows().collect();
        let picture = [Window {
            first: 0,
            rows: grid.patches(),
        }];
        let mut hidden = ends.start(pixels, grid);
        for block in 0..dims.blocks {
            let seen = if dims.attends_whole_image(block) {
                &picture
            } else {
                windows.as_slice()
            };
            hidden = self.block(block).apply(&hidden, seen, &rotations);
        }
        ends.finish(&hidden, grid)
    }
}

/// The rows of the tower on the GPU, the same bits twice.
fn encode_twice(projector: &Projector, pixels: &[u8], grid: PatchGrid) -> Vec<f32> {
    let tower = VisionTower::load(&projector.device, &projector.file).unwrap();
    let encode = || tower.encode(&projector.device, pixels, grid).unwrap();
    let [once, again] = [encode(), encode()].map(|rows| rows.read::<u16>().unwrap());
    assert!(once == again, "another run gives other bits");
    read_bf16(&projector.device.buffer_with(&once).unwrap())
}

#[test]
#[ignore = "needs SPLASH_RUST_GLIMMER_MMPROJ and reference/"]
fn the_reference_gives_the_fixtures_rows() {
    let fixture = Fixture::read();
    let begun = Instant::now();
    let rows = Reference(&Projector::open()).encode(&fixture.pixels, fixture.grid);
    let distance = Distance::between(&rows, &fixture.rows);
    println!("on the CPU {distance:?}, {:.0?}", begun.elapsed());
    assert!(distance.within(1e-3, 1e-2), "{distance:?}");
}

/// Upstream's bars: half as much again as its own tower's distance.
#[test]
#[ignore = "needs SPLASH_RUST_GLIMMER_MMPROJ and reference/"]
fn the_tower_gives_the_fixtures_rows() {
    let fixture = Fixture::read();
    let rows = encode_twice(&Projector::open(), &fixture.pixels, fixture.grid);
    let distance = Distance::between(&rows, &fixture.rows);
    println!("{distance:?}");
    assert!(distance.within(0.0414, 0.186), "{distance:?}");
}

/// The fixture's windows lie on each other alone: its picture on its side has
/// its bars. Those of a larger one, or of hard edges, need not hold: there bf16
/// takes the CPU's rows further from the fp32 ones too.
#[test]
#[ignore = "needs SPLASH_RUST_GLIMMER_MMPROJ"]
fn windows_side_by_side_give_the_references_rows() {
    let projector = Projector::open();
    let grid = PatchGrid::new(2, 34).unwrap();
    let pixels = picture(grid);
    let rows = encode_twice(&projector, &pixels, grid);
    let distance = Distance::between(&rows, &Reference(&projector).encode(&pixels, grid));
    println!("{distance:?}");
    assert!(distance.within(0.0414, 0.186), "{distance:?}");
}

#[test]
#[ignore = "needs SPLASH_RUST_GLIMMER_MMPROJ"]
fn a_picture_of_any_size_has_finite_rows() {
    let projector = Projector::open();
    let device = &projector.device;
    let tower = VisionTower::load(device, &projector.file).unwrap();
    for (height, width) in [(2, 2), (28, 28), (64, 64), (128, 128), (2, 8192)] {
        let grid = PatchGrid::new(height, width).unwrap();
        let pixels = picture(grid);
        let (rows, report) = tower.encode_reported(device, &pixels, grid).unwrap();
        assert!(read_bf16(&rows).iter().all(|value| value.is_finite()));
        println!(
            "{} tokens: {:.2?}, {:.2?} of the GPU in {} command buffers, {:.0?} at most",
            grid.tokens(),
            report.wall_time,
            report.gpu_time,
            report.command_buffers,
            report.longest_buffer
        );
        assert!(report.longest_buffer < Duration::from_millis(500));
    }
    let short = tower.encode(device, &[0; 3], PatchGrid::new(2, 2).unwrap());
    println!("{}", short.unwrap_err());
}
