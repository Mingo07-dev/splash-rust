//! Qwen4's vision tower: its own operations against the CPU reference and, on
//! the real weights, its rows against those of upstream's fixture, which the
//! model's own code made in fp32.
//!
//! Run, with no other model in memory (2 min): `SPLASH_RUST_M6_MMPROJ=<path> cargo test -p splash-model --release --test qwen_vision -- --include-ignored --nocapture --test-threads=1`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::time::Instant;

use common::rows::{noise, run};
use common::vision::{Distance, Fixture, check_sizes, encode_twice, picture};
use common::{BF16_ERROR, assert_close, read_bf16, stored, to_bf16};
use splash_gguf::GgufFile;
use splash_metal::{Buffer, Device};
use splash_model::float::bf16_round;
use splash_model::ops::{
    QUERY_COLUMNS, plane_rows, split_heads, square_patch_positions, square_patch_rows,
};
use splash_model::vision::qwen4::dimensions::QWEN4;
use splash_model::vision::qwen4::reference::{self, Block, Ends};
use splash_model::vision::reference::{Dense, LayerNorm};
use splash_model::vision::{PatchGrid, VisionTower};

const HIDDEN: usize = QWEN4.hidden as usize;
const HEAD: usize = QWEN4.head as usize;
const HEADS: usize = QWEN4.heads as usize;
const OUTPUT: u32 = QWEN4.output;
const PATCH: u32 = QWEN4.patch;
/// Upstream's bars for its own tower on the fixture.
const BARS: [f64; 2] = [0.03, 0.15];

fn grids() -> [PatchGrid; 3] {
    [(2, 2), (6, 34), (48, 52)].map(|(height, width)| PatchGrid::new(height, width).unwrap())
}

/// Values that bf16 represents.
fn rounded(count: usize, seed: u64) -> Vec<f32> {
    let values = noise(count, seed, 3.0).into_iter();
    values.map(bf16_round).collect()
}

/// Buffers of `count` values that are no numbers.
fn no_bf16(device: &Device, count: usize) -> Buffer {
    device.buffer_with(&vec![0x7FC0u16; count]).unwrap()
}

fn no_floats(device: &Device, count: usize) -> Buffer {
    device.buffer_with(&vec![f32::NAN; count]).unwrap()
}

#[test]
fn patches_are_the_pictures_pixels_square_by_square() {
    let device = Device::new().unwrap();
    for grid in grids() {
        let bytes = noise(grid.pixel_bytes(PATCH), 5, 128.0);
        let pixels: Vec<u8> = bytes.into_iter().map(|x| (x + 128.0) as u8).collect();
        let given = device.buffer_with(&pixels).unwrap();
        let rows = no_bf16(&device, (grid.patches() * QWEN4.patch_values()) as usize);
        run(&device, |graph| {
            square_patch_rows(graph, grid, &given, &rows);
        });
        // The kernel multiplies by the reciprocal: at most one bf16 step.
        let wanted = reference::patches(&pixels, grid);
        assert_close("patches", &read_bf16(&rows), &wanted, BF16_ERROR, 1e-6);
    }
}

#[test]
fn positions_stretch_the_table_from_corner_to_corner() {
    let device = Device::new().unwrap();
    let table = rounded(48 * 48 * HIDDEN, 7);
    let given = device.buffer_with(&to_bf16(&table)).unwrap();
    for grid in grids() {
        let patches = grid.patches() as usize;
        let hidden = no_floats(&device, patches * HIDDEN);
        let [cosines, sines] = [0, 1].map(|_| no_floats(&device, patches * HEAD));
        run(&device, |graph| {
            square_patch_positions(graph, grid, &given, &hidden, [&cosines, &sines]);
        });
        let wanted = reference::positions(&table, grid);
        assert_close("positions", &hidden.read().unwrap(), &wanted, 0.0, 3e-5);
        // Both halves of a head turn alike.
        let turns = reference::rotations(grid);
        for (buffer, part) in [(cosines, 0), (sines, 1)] {
            let patches = turns.as_chunks::<{ HEAD / 2 }>().0.iter();
            let wanted: Vec<f32> = patches
                .flat_map(|turns| [*turns; 2].concat())
                .map(|turn| turn[part])
                .collect();
            assert_close("turns", &buffer.read().unwrap(), &wanted, 0.0, 1e-5);
        }
    }
}

#[test]
fn each_head_has_its_turned_rows_and_zeros_after_them() {
    let device = Device::new().unwrap();
    let grid = grids()[1];
    let patches = grid.patches() as usize;
    let rows = rounded(patches * 3 * HIDDEN, 9);
    let turns = reference::rotations(grid);
    let [cosines, sines] = [0, 1].map(|part| {
        let patches = turns.as_chunks::<{ HEAD / 2 }>().0.iter();
        let twice = patches.flat_map(|turns| [*turns; 2].concat());
        let values: Vec<f32> = twice.map(|turn| turn[part]).collect();
        device.buffer_with(&values).unwrap()
    });
    let given = device.buffer_with(&to_bf16(&rows)).unwrap();
    let padded = plane_rows(grid.patches()) as usize;
    let widths = [QUERY_COLUMNS as usize, QUERY_COLUMNS as usize, HEAD];
    let planes = widths.map(|width| no_bf16(&device, HEADS * padded * width));
    run(&device, |graph| {
        let turns = [&cosines, &sines];
        split_heads(graph, grid.patches(), &given, turns, planes.each_ref());
    });
    for (part, (plane, width)) in planes.iter().zip(widths).enumerate() {
        let parts = rows.as_chunks::<HIDDEN>().0.iter();
        let mut of_part: Vec<f32> = parts.skip(part).step_by(3).flatten().copied().collect();
        if part < 2 {
            of_part = reference::rotate(&of_part, &turns);
        }
        let mut wanted = vec![0.0; HEADS * padded * width];
        for (at, values) in of_part.as_chunks::<HEAD>().0.iter().enumerate() {
            let (patch, head) = (at / HEADS, at % HEADS);
            wanted[(head * padded + patch) * width..][..HEAD].copy_from_slice(values);
        }
        assert_close("plane", &read_bf16(plane), &wanted, BF16_ERROR, 1e-5);
    }
}

fn open() -> GgufFile {
    let path = std::env::var("SPLASH_RUST_M6_MMPROJ").expect("set SPLASH_RUST_M6_MMPROJ");
    GgufFile::open(path).expect("the projector opens")
}

/// The tower on the CPU, which holds the values of one block at a time.
struct Reference<'a>(&'a GgufFile);

impl Reference<'_> {
    fn values(&self, name: &str, columns: usize, rows: usize) -> Vec<f32> {
        stored(self.0, name, columns, 0..rows)
    }

    fn norm(&self, prefix: &str) -> LayerNorm {
        let part = |part| self.values(&format!("{prefix}.{part}"), HIDDEN, 1);
        LayerNorm([part("weight"), part("bias")])
    }

    fn dense(&self, prefix: &str, columns: usize, rows: usize) -> Dense {
        Dense {
            matrix: self.values(&format!("{prefix}.weight"), columns, rows),
            bias: self.values(&format!("{prefix}.bias"), rows, 1),
        }
    }

    fn block(&self, block: u32) -> Block {
        let name = |part: &str| format!("v.blk.{block}.{part}");
        let mlp = QWEN4.mlp as usize;
        Block {
            attention_norm: self.norm(&name("ln1")),
            query_key_value: self.dense(&name("attn_qkv"), HIDDEN, 3 * HIDDEN),
            output: self.dense(&name("attn_out"), HIDDEN, HIDDEN),
            mlp_norm: self.norm(&name("ln2")),
            up: self.dense(&name("ffn_up"), HIDDEN, mlp),
            down: self.dense(&name("ffn_down"), mlp, HIDDEN),
        }
    }

    /// The matrix of the patches, of each colour both frames in turn.
    fn patch(&self) -> Dense {
        let pixels = (PATCH * PATCH) as usize;
        let frames = ["v.patch_embd.weight", "v.patch_embd.weight.1"]
            .map(|name| self.values(name, 3 * pixels, HIDDEN));
        let mut matrix = Vec::with_capacity(HIDDEN * QWEN4.patch_values() as usize);
        for at in 0..HIDDEN * 3 {
            for frame in &frames {
                matrix.extend(&frame[at * pixels..][..pixels]);
            }
        }
        let bias = self.values("v.patch_embd.bias", HIDDEN, 1);
        Dense { matrix, bias }
    }

    fn encode(&self, pixels: &[u8], grid: PatchGrid) -> Vec<f32> {
        let merged = QWEN4.merged() as usize;
        let cells = (QWEN4.table * QWEN4.table) as usize;
        let ends = Ends {
            patch: self.patch(),
            positions: self.values("v.position_embd.weight", HIDDEN, cells),
            output_norm: self.norm("v.post_ln"),
            projector: [
                self.dense("mm.0", merged, merged),
                self.dense("mm.2", merged, OUTPUT as usize),
            ],
        };
        let rotations = reference::rotations(grid);
        let mut hidden = ends.start(pixels, grid);
        for block in 0..QWEN4.blocks {
            hidden = self.block(block).apply(&hidden, &rotations);
        }
        ends.finish(&hidden)
    }
}

#[test]
#[ignore = "needs SPLASH_RUST_M6_MMPROJ and reference/"]
fn the_reference_gives_the_fixtures_rows() {
    let fixture = Fixture::read("qwen4-35b-a3b");
    let begun = Instant::now();
    let rows = Reference(&open()).encode(&fixture.pixels, fixture.grid);
    let distance = Distance::between(&rows, &fixture.rows, OUTPUT);
    println!("on the CPU {distance:?}, {:.0?}", begun.elapsed());
    assert!(distance.within(1e-3, 1e-2), "{distance:?}");
}

/// The fixture's rows, the same bits after a larger picture; and those of the
/// CPU for a picture of another shape.
#[test]
#[ignore = "needs SPLASH_RUST_M6_MMPROJ and reference/"]
fn the_tower_gives_the_fixtures_rows() {
    let (file, device) = (open(), Device::new().unwrap());
    let tower = VisionTower::load(&device, &file).unwrap();
    let fixture = Fixture::read("qwen4-35b-a3b");
    let encode = || encode_twice(&device, &tower, &fixture.pixels, fixture.grid);
    let rows = encode();
    let distance = Distance::between(&rows, &fixture.rows, OUTPUT);
    println!("{distance:?}");

    let grid = PatchGrid::new(4, 34).unwrap();
    let pixels = picture(grid, PATCH);
    let other = encode_twice(&device, &tower, &pixels, grid);
    let of_other = Distance::between(&other, &Reference(&file).encode(&pixels, grid), OUTPUT);
    println!("{grid:?}: {of_other:?}");

    assert!(
        encode() == rows,
        "a larger picture before it changes its rows"
    );
    let [relative, worst_row] = BARS;
    assert!(distance.within(relative, worst_row), "{distance:?}");
    assert!(of_other.within(relative, worst_row), "{of_other:?}");
}

#[test]
#[ignore = "needs SPLASH_RUST_M6_MMPROJ"]
fn a_picture_of_any_size_has_finite_rows() {
    let (file, device) = (open(), Device::new().unwrap());
    let before = device.allocated_size();
    let tower = VisionTower::load(&device, &file).unwrap();
    let loaded = device.allocated_size() - before;
    println!("{:.2} GiB", loaded as f64 / f64::from(1 << 30));
    let sizes = [(2, 2), (4, 6), (28, 28), (64, 64), (128, 128), (2, 8192)];
    check_sizes(&device, &tower, &sizes, |grid| picture(grid, PATCH));
}
