//! The operations of an fp32 residual stream (Muse Glimmer's) on constructed
//! rows, which need no model: its norms, its rows in bf16 and the finish of
//! its logits, each against the CPU reference.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::rows::{ProjectionRows, noise, run};
use common::{BF16_ERROR, assert_close, read_bf16, to_bf16};
use splash_metal::{Buffer, Device};
use splash_model::float::bf16_round;
use splash_model::ops::{
    LogitFinish, RowsAt, StreamRows, add_residual, add_residual_and_norm, copy_stream_rows,
    finish_logits, norm_stream, norm_tokens, replace_stream_rows,
};
use splash_model::reference::{rms_norm, softcap};

const WIDTH: usize = 6656;
/// The epsilon of the norms that read the stream, and of those that end a
/// sublayer.
const NORM: f64 = 1e-5;
const POST: f64 = 1e-8;
/// Rounding of the fp32 sums and products of a norm, relative to its value.
const FP32_ERROR: f32 = 2e-6;
/// Rows of a step and the root mean square of their values: at the smallest,
/// 1e-8 is as large as the mean square, and 1e-5 is most of the sum at 1e-3.
const CASES: [(usize, f32); 6] = [
    (1, 1.0),
    (8, 40.0),
    (64, 1.0),
    (1, 1e-3),
    (8, 1e-4),
    (64, 1e-3),
];

fn weight(seed: u64) -> Vec<f32> {
    noise(WIDTH, seed, 0.5).iter().map(|w| w + 1.0).collect()
}

fn rounded(values: &[f32]) -> Vec<f32> {
    values.iter().map(|&x| bf16_round(x)).collect()
}

#[test]
fn a_norm_of_the_stream_leaves_bf16_rows_and_their_table() {
    let device = Device::new().unwrap();
    let weights = weight(1);
    let bound = device.buffer_with(&weights).unwrap();
    for (rows, scale) in CASES {
        let label = format!("{rows} rows of {scale}");
        let input = noise(rows * WIDTH, 2, scale);
        let buffer = device.buffer_with(&input).unwrap();
        let stream = StreamRows {
            buffer: &buffer,
            width: WIDTH as u32,
            rows: rows as u32,
        };
        let plain = ProjectionRows::new(&device, WIDTH, rows);
        let tabulated = ProjectionRows::new(&device, WIDTH, rows);
        run(&device, |g| {
            norm_stream(g, stream, &bound, plain.plain());
            norm_stream(g, stream, &bound, tabulated.tabulated());
        });
        let want = rms_norm(&input, &weights, NORM);
        let got = plain.values(rows);
        assert_close(&label, &got, &want, BF16_ERROR, 0.0);
        assert!(tabulated.values(rows) == got, "{label}: with a table");
        assert!(tabulated.table_is_of_rows(&device), "{label}: its table");

        run(&device, |g| norm_tokens(g, stream, &bound));
        let got: Vec<f32> = buffer.read().unwrap();
        assert_close(&label, &got, &want, FP32_ERROR, 0.0);
    }
}

#[test]
fn a_sublayer_ends_in_the_stream_and_the_next_norm_reads_it() {
    let device = Device::new().unwrap();
    let (post, next) = (weight(3), weight(4));
    let [post_bound, next_bound] = [&post, &next].map(|w| device.buffer_with(w).unwrap());
    for (rows, scale) in CASES {
        let label = format!("{rows} rows of {scale}");
        let branch = rounded(&noise(rows * WIDTH, 5, scale));
        let branch_rows = device.buffer_with(&to_bf16(&branch)).unwrap();
        // A stream as small as its norms' epsilon, where the scale is small.
        let before = noise(rows * WIDTH, 6, scale);
        let streams: [Buffer; 3] = std::array::from_fn(|_| device.buffer_with(&before).unwrap());
        let [alone, fused, tabulated] = streams.each_ref().map(|buffer| StreamRows {
            buffer,
            width: WIDTH as u32,
            rows: rows as u32,
        });
        let plain = ProjectionRows::new(&device, WIDTH, rows);
        let table = ProjectionRows::new(&device, WIDTH, rows);
        let weights = [&post_bound, &next_bound];
        run(&device, |g| {
            add_residual(g, alone, &branch_rows, &post_bound);
            add_residual_and_norm(g, fused, &branch_rows, weights, plain.plain());
            add_residual_and_norm(g, tabulated, &branch_rows, weights, table.tabulated());
        });

        let normed = rms_norm(&branch, &post, POST);
        let got: Vec<f32> = streams[0].read().unwrap();
        for (i, ((&g, &x), &n)) in got.iter().zip(&before).zip(&normed).enumerate() {
            let allowed = (x.abs() + n.abs()) * FP32_ERROR;
            assert!(
                (g - (x + n)).abs() <= allowed,
                "{label}: value {i} is {g}, wanted {} ± {allowed}",
                x + n
            );
        }
        assert!(streams[1].read::<f32>().unwrap() == got, "{label}: fused");
        assert!(streams[2].read::<f32>().unwrap() == got, "{label}: table");
        let want = rms_norm(&got, &next, NORM);
        let next_rows = plain.values(rows);
        assert_close(&label, &next_rows, &want, BF16_ERROR, 0.0);
        assert!(table.values(rows) == next_rows, "{label}: with a table");
        assert!(table.table_is_of_rows(&device), "{label}: its table");
    }
}

#[test]
fn rows_of_the_stream_are_copied_in_bf16() {
    let device = Device::new().unwrap();
    let input = noise(5 * WIDTH, 7, 3.0);
    let source = device.buffer_with(&input).unwrap();
    let destination = device.buffer_with(&vec![0u16; 3 * 2 * WIDTH]).unwrap();
    // Rows 2 to 4 into the second half of rows twice as wide.
    let at = |buffer, row, stride: usize, column: usize| RowsAt {
        buffer,
        row,
        stride: stride as u32,
        column: column as u32,
    };
    run(&device, |g| {
        let from = at(&source, 2, WIDTH, 0);
        let to = at(&destination, 0, 2 * WIDTH, WIDTH);
        copy_stream_rows(g, from, to, 3, WIDTH as u32);
    });
    let got = read_bf16(&destination);
    let copied = got.as_chunks::<{ 2 * WIDTH }>().0.iter();
    for (row, want) in copied.zip(input[2 * WIDTH..].as_chunks::<WIDTH>().0) {
        assert!(row[..WIDTH].iter().all(|&x| x == 0.0));
        assert!(row[WIDTH..] == rounded(want));
    }
}

#[test]
fn rows_of_a_picture_replace_those_of_the_stream() {
    let device = Device::new().unwrap();
    let text = noise(6 * WIDTH, 9, 3.0);
    let picture = noise(4 * WIDTH, 10, 3.0);
    let stream = device.buffer_with(&text).unwrap();
    let source = device.buffer_with(&to_bf16(&picture)).unwrap();
    let at = |buffer, row| RowsAt {
        buffer,
        row,
        stride: WIDTH as u32,
        column: 0,
    };
    // Rows 1 and 2 of the picture over the stream's 3 and 4.
    run(&device, |g| {
        replace_stream_rows(g, at(&source, 1), at(&stream, 3), 2, WIDTH as u32);
    });
    let mut want = text;
    want[3 * WIDTH..5 * WIDTH].copy_from_slice(&rounded(&picture[WIDTH..3 * WIDTH]));
    assert!(stream.read::<f32>().unwrap() == want);
}

#[test]
fn logits_are_capped_and_those_past_the_tokens_never_drawn() {
    let device = Device::new().unwrap();
    let finish = LogitFinish {
        vocabulary: 1000,
        tokens: 990,
        softcap: 20.0,
    };
    for rows in [1, 8, 64] {
        let logits = noise(rows * 1000, 8, 60.0);
        let buffer = device.buffer_with(&logits).unwrap();
        run(&device, |g| finish_logits(g, &buffer, rows as u32, finish));
        let got: Vec<f32> = buffer.read().unwrap();
        let finished = got.as_chunks::<1000>().0.iter();
        for (got, row) in finished.zip(logits.as_chunks::<1000>().0) {
            let want: Vec<f32> = row[..990].iter().map(|&x| softcap(x, 20.0)).collect();
            assert_close("softcap", &got[..990], &want, 1e-6, 1e-6);
            assert!(got[990..].iter().all(|&x| x == f32::NEG_INFINITY));
        }
    }
}
