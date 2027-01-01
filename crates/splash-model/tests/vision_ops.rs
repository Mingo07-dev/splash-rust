//! The operations of the vision tower on constructed rows, against the CPU
//! reference.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::ops::Range;

use common::rows::{noise, run};
use common::{BF16_ERROR, SUM_ERROR, assert_close, read_bf16, to_bf16};
use splash_metal::{Buffer, CommandGraph, Device};
use splash_model::float::bf16_round;
use splash_model::ops::{
    HeadRows, RowsAt, StreamRows, attend_heads, layer_norm, layer_norm_stream, merge_patches,
    patch_positions, patch_rows, turn_heads,
};
use splash_model::vision::PatchGrid;
use splash_model::vision::glimmer::dimensions::{MUSE_GLIMMER, PATCH_COLUMNS};
use splash_model::vision::glimmer::reference;
use splash_model::vision::reference::{attend, layer_norm as normalized};
use splash_model::vision::weights::LayerNormWeights;

const HIDDEN: usize = MUSE_GLIMMER.hidden as usize;
const HEAD: usize = MUSE_GLIMMER.head as usize;
const HEADS: u32 = MUSE_GLIMMER.heads;

/// Of one window, of two on each other, and of six of three sizes.
fn grids() -> [PatchGrid; 3] {
    [(2, 2), (34, 2), (40, 70)].map(|(height, width)| PatchGrid::new(height, width).unwrap())
}

fn bf16_of(device: &Device, values: &[f32]) -> Buffer {
    device.buffer_with(&to_bf16(values)).unwrap()
}

/// Values that bf16 represents.
fn rounded(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let values = noise(count, seed, scale).into_iter();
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
fn patches_are_the_pictures_pixels_in_the_windows_order() {
    let device = Device::new().unwrap();
    for grid in grids() {
        let bytes = noise(grid.pixel_bytes(MUSE_GLIMMER.patch), 5, 128.0);
        let pixels: Vec<u8> = bytes.into_iter().map(|x| (x + 128.0) as u8).collect();
        let given = device.buffer_with(&pixels).unwrap();
        let rows = no_bf16(&device, (grid.patches() * PATCH_COLUMNS) as usize);
        run(&device, |graph| patch_rows(graph, grid, &given, &rows));
        let wanted = reference::patches(&pixels, grid)
            .into_iter()
            .map(bf16_round);
        assert!(read_bf16(&rows).into_iter().eq(wanted), "{grid:?}");
    }
}

#[test]
fn positions_stretch_the_table_over_the_picture() {
    let device = Device::new().unwrap();
    let table = rounded(32 * 32 * HIDDEN, 7, 1.0);
    let given = bf16_of(&device, &table);
    for grid in grids() {
        let patches = grid.patches() as usize;
        let hidden = no_floats(&device, patches * HIDDEN);
        let [cosines, sines] = [0, 1].map(|_| no_floats(&device, patches * HEAD));
        run(&device, |graph| {
            patch_positions(graph, grid, &given, &hidden, [&cosines, &sines]);
        });
        let wanted = reference::positions(&table, grid);
        assert_close("positions", &hidden.read().unwrap(), &wanted, 0.0, 1e-5);
        // A pair's two values turn alike.
        let turns = reference::rotations(grid);
        for (buffer, part) in [(cosines, 0), (sines, 1)] {
            let twice = turns.iter().flat_map(|turn| [turn[part]; 2]);
            let wanted: Vec<f32> = twice.collect();
            assert_close("turns", &buffer.read().unwrap(), &wanted, 0.0, 1e-5);
        }
    }
}

#[test]
fn queries_and_keys_turn_by_their_patches_places() {
    let device = Device::new().unwrap();
    let grid = grids()[1];
    let patches = grid.patches() as usize;
    let rows = rounded(patches * 2 * HIDDEN, 9, 4.0);
    let turns = reference::rotations(grid);
    let twice = |part: usize| -> Vec<f32> { turns.iter().flat_map(|t| [t[part]; 2]).collect() };
    let turned = bf16_of(&device, &rows);
    let [cosines, sines] = [0, 1].map(|part| device.buffer_with(&twice(part)).unwrap());
    run(&device, |graph| {
        turn_heads(graph, grid.patches(), &turned, [&cosines, &sines]);
    });
    let turned = read_bf16(&turned);
    // The queries of a patch and its keys.
    for half in 0..2 {
        let of = |rows: &[f32]| -> Vec<f32> {
            let halves = rows.as_chunks::<HIDDEN>().0.iter();
            halves.skip(half).step_by(2).flatten().copied().collect()
        };
        let wanted = reference::rotate(&of(&rows), &turns);
        assert_close("turned", &of(&turned), &wanted, BF16_ERROR, 1e-5);
    }
}

#[test]
fn a_squares_patches_become_one_row() {
    let device = Device::new().unwrap();
    for grid in grids() {
        let rows = rounded(grid.patches() as usize * HIDDEN, 15, 2.0);
        let given = bf16_of(&device, &rows);
        let merged = no_bf16(&device, rows.len());
        run(&device, |graph| merge_patches(graph, grid, &given, &merged));
        assert!(
            read_bf16(&merged) == reference::merge(&rows, grid),
            "{grid:?}"
        );
    }
}

#[test]
fn a_layer_norm_leaves_bf16_rows_or_changes_the_stream() {
    const ROWS: usize = 5;
    let device = Device::new().unwrap();
    let rows = noise(ROWS * HIDDEN, 21, 30.0);
    let [weight, bias] = [23, 25].map(|seed| rounded(HIDDEN, seed, 1.0));
    let weights = LayerNormWeights {
        weight: bf16_of(&device, &weight),
        bias: bf16_of(&device, &bias),
    };
    let stream = device.buffer_with(&rows).unwrap();
    let output = no_bf16(&device, rows.len());
    let given = StreamRows {
        buffer: &stream,
        width: MUSE_GLIMMER.hidden,
        rows: ROWS as u32,
    };
    let epsilon = MUSE_GLIMMER.norm_epsilon;
    run(&device, |graph| {
        layer_norm(graph, given, &weights, epsilon, &output);
        layer_norm_stream(graph, given, &weights, epsilon);
    });
    let wanted = normalized(&rows, [&weight, &bias], epsilon);
    assert_close("bf16", &read_bf16(&output), &wanted, BF16_ERROR, 1e-5);
    assert_close("fp32", &stream.read().unwrap(), &wanted, 0.0, 1e-5);
}

/// Rows as the tower keeps them: a patch's queries before its keys, the first
/// to attend at `first`.
fn tower_rows<'a>([query_key, values, output]: [&'a Buffer; 3], first: u32) -> HeadRows<'a> {
    let hidden = MUSE_GLIMMER.hidden;
    let at = |buffer, row, stride, column| RowsAt {
        buffer,
        row,
        stride,
        column,
    };
    HeadRows {
        head: MUSE_GLIMMER.head,
        head_strides: [MUSE_GLIMMER.head; 4],
        queries: at(query_key, first, 2 * hidden, 0),
        keys: at(query_key, first, 2 * hidden, hidden),
        values: at(values, first, hidden, 0),
        output: at(output, 0, hidden, 0),
    }
}

#[test]
fn heads_read_the_values_of_all_rows() {
    const FIRST: usize = 3;
    let device = Device::new().unwrap();
    for rows in [4usize, 64, 1024, 2800] {
        // The rows before and after are other windows'.
        let held = FIRST + rows.next_multiple_of(32);
        let query_key = rounded(held * 2 * HIDDEN, 31, 3.0);
        let values = rounded(held * HIDDEN, 33, 2.0);
        let given = [&query_key, &values].map(|rows| bf16_of(&device, rows));
        let read_by = |parts: &[Range<u32>]| {
            let output = no_bf16(&device, rows * HIDDEN);
            let at = tower_rows([&given[0], &given[1], &output], FIRST as u32);
            run(&device, |graph| {
                for heads in parts {
                    attend_heads(graph, at, rows as u32, heads.clone()).unwrap();
                }
            });
            read_bf16(&output)
        };
        let read = read_by(&[Range {
            start: 0,
            end: HEADS,
        }]);
        let parts = read_by(&[0..5, 5..6, 6..HEADS]);
        assert!(read == parts, "{rows} rows by parts of the heads");

        let of = |half: usize, row: usize| {
            query_key[((FIRST + row) * 2 + half) * HIDDEN..][..HIDDEN].to_vec()
        };
        let keys: Vec<f32> = (0..rows).flat_map(|row| of(1, row)).collect();
        for row in [0, rows / 2 - 1, rows - 1] {
            let values = &values[FIRST * HIDDEN..][..rows * HIDDEN];
            let wanted = attend::<HIDDEN, HEAD>(&of(0, row), &keys, values);
            let got = &read[row * HIDDEN..][..HIDDEN];
            for (column, (got, (value, magnitude))) in got.iter().zip(wanted).enumerate() {
                // The probabilities are rounded to bf16.
                let allowed = value.abs() * BF16_ERROR + magnitude * (1.0 / 512.0 + SUM_ERROR);
                assert!(
                    (got - value).abs() <= allowed,
                    "{rows} rows: row {row}, column {column} is {got}, wanted {value} ± {allowed}"
                );
            }
        }
    }
}

#[test]
fn heads_without_their_rows_are_refused() {
    let device = Device::new().unwrap();
    let [query_key, values] = [2, 1].map(|halves| no_bf16(&device, 40 * halves * HIDDEN));
    let at = tower_rows([&query_key, &values, &values], 0);
    let mut graph = CommandGraph::new();
    assert!(attend_heads(&mut graph, at, 32, 0..HEADS).is_ok());
    // The keys are read up to a multiple of 32.
    assert!(attend_heads(&mut graph, at, 33, 0..HEADS).is_err());
}
