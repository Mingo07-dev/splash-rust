//! Muse Glimmer's vision tower on its real weights: its rows against those of
//! upstream's fixture, which the model's own code made of this projector in
//! fp32, and against the CPU reference; what a picture takes.
//!
//! Run, with no other model in memory (2 min): `SPLASH_RUST_GLIMMER_MMPROJ=<path> cargo test -p splash-model --release --test vision_tower -- --ignored --nocapture --test-threads=1`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::time::Instant;

use common::stored;
use common::vision::{Distance, Fixture, Projector, check_sizes, encode_twice, picture};
use splash_model::vision::glimmer::dimensions::{MUSE_GLIMMER, PATCH_COLUMNS};
use splash_model::vision::glimmer::reference::{self, Block, Ends};
use splash_model::vision::reference::{Dense, LayerNorm};
use splash_model::vision::{PatchGrid, Window};

const HIDDEN: usize = MUSE_GLIMMER.hidden as usize;
const OUTPUT: u32 = MUSE_GLIMMER.output;
const PATCH: u32 = MUSE_GLIMMER.patch;
const FIXTURE: &str = "muse-glimmer-1.5-30b";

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
                self.dense("mm.2", middle, OUTPUT as usize),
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

#[test]
#[ignore = "needs SPLASH_RUST_GLIMMER_MMPROJ and reference/"]
fn the_reference_gives_the_fixtures_rows() {
    let fixture = Fixture::read(FIXTURE);
    let begun = Instant::now();
    let rows = Reference(&Projector::open()).encode(&fixture.pixels, fixture.grid);
    let distance = Distance::between(&rows, &fixture.rows, OUTPUT);
    println!("on the CPU {distance:?}, {:.0?}", begun.elapsed());
    assert!(distance.within(1e-3, 1e-2), "{distance:?}");
}

/// Upstream's bars: half as much again as its own tower's distance.
#[test]
#[ignore = "needs SPLASH_RUST_GLIMMER_MMPROJ and reference/"]
fn the_tower_gives_the_fixtures_rows() {
    let fixture = Fixture::read(FIXTURE);
    let projector = Projector::open();
    let rows = encode_twice(
        &projector.device,
        &projector.tower(),
        &fixture.pixels,
        fixture.grid,
    );
    let distance = Distance::between(&rows, &fixture.rows, OUTPUT);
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
    let pixels = picture(grid, PATCH);
    let rows = encode_twice(&projector.device, &projector.tower(), &pixels, grid);
    let distance = Distance::between(&rows, &Reference(&projector).encode(&pixels, grid), OUTPUT);
    println!("{distance:?}");
    assert!(distance.within(0.0414, 0.186), "{distance:?}");
}

#[test]
#[ignore = "needs SPLASH_RUST_GLIMMER_MMPROJ"]
fn a_picture_of_any_size_has_finite_rows() {
    let projector = Projector::open();
    let device = &projector.device;
    let tower = projector.tower();
    let sizes = [(2, 2), (28, 28), (64, 64), (128, 128), (2, 8192)];
    check_sizes(device, &tower, &sizes, |grid| picture(grid, PATCH));
    let short = tower.encode(device, &[0; 3], PatchGrid::new(2, 2).unwrap());
    println!("{}", short.unwrap_err());
}
