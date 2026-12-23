//! A Q8_0 matvec of a real M6 tensor through the production kernels: the weight
//! rows are repacked into the MDGG0001 planes on the GPU (`gguf_repack_apple7_8`),
//! then multiplied by one bf16 row on the decode column tile (`gguf_column_a_f32`),
//! and checked against `splash_gguf` CPU dequantisation plus an f64 matvec.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-metal --release --test m6_q8_0_matvec -- --ignored`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use splash_gguf::{GgufFile, TensorType, dequantize_to_vec};
use splash_metal::{Buffer, CommandGraph, Device, Dispatch, Grid, PipelineKey, Size3, Storage};

/// `GGUF_FMT_Q80` of `kernels/src/metal/abi/QuantFormat.h`.
const FMT_Q8_0: u32 = 6;
/// `QUANT_TILE_ROWS`: the repack takes whole tiles of rows.
const TILE_ROWS: u32 = 64;
/// Q8_0 block: an f16 scale and 32 int8 values.
const Q8_0_BLOCK_BYTES: u32 = 34;
/// Plane0 bytes per row and group of 32 (`kQuantFormats`), and meta bytes (d).
const PLANE0_BYTES: u32 = 32;
const META_BYTES: u32 = 2;
/// `GGUF_COLUMN_COLUMNS` and `GGUF_COLUMN_THREADS`.
const COLUMN_COLUMNS: u32 = 32;
const COLUMN_THREADS: u32 = 256;
/// Rows of the tensor the test multiplies (output columns).
const MAX_ROWS: u32 = 512;

/// `GgufRepackParams` of `kernels/src/metal/abi/GgufRepack.h` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct GgufRepackParams {
    rows: u32,
    input_size: u32,
    fmt: u32,
    src_row_bytes: u32,
    dst_plane1: u32,
    dst_meta: u32,
}

/// `GgufColumnParams` of `kernels/src/metal/abi/Gguf.h` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct GgufColumnParams {
    rows: u32,
    input_size: u32,
    out_stride: u32,
    out_offset: u32,
    format: u32,
    splits: u32,
}

/// Rounds to bf16 by round-to-nearest-even, as bits.
fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let rounded = bits + 0x7FFF + ((bits >> 16) & 1);
    (rounded >> 16) as u16
}

fn bf16_value(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// A deterministic input row in about [-1, 1], already bf16.
fn input_row(k: usize) -> Vec<u16> {
    (0..k)
        .map(|i| {
            let x = ((i as u64 * 2_654_435_761) % 2001) as f32 / 1000.0 - 1.0;
            bf16_bits(x)
        })
        .collect()
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn q8_0_matvec_on_the_column_tile_matches_cpu_dequant() {
    let path = std::env::var("SPLASH_RUST_M6_GGUF").expect("set SPLASH_RUST_M6_GGUF");
    let file = GgufFile::open(&path).expect("the M6 GGUF opens");
    let info = file
        .tensors()
        .iter()
        .find(|t| {
            t.dtype == TensorType::Q8_0
                && t.dims.len() >= 2
                && t.dims[2..].iter().all(|&d| d == 1)
                && t.dims[0] % 256 == 0
                && t.dims[1] % u64::from(TILE_ROWS) == 0
        })
        .expect("a 2-D Q8_0 tensor with K % 256 == 0");
    let view = file.tensor(&info.name).unwrap();
    let k = view.dims[0] as u32;
    let rows = (view.dims[1] as u32).min(MAX_ROWS);
    let groups = k / 32;
    let row_bytes = groups * Q8_0_BLOCK_BYTES;
    let weights = &view.bytes[..(rows * row_bytes) as usize];

    let device = Device::new().unwrap();
    let source = device.buffer_with(weights).unwrap();
    let plane0_len = rows * groups * PLANE0_BYTES;
    let meta_len = rows * groups * META_BYTES;
    let image = device
        .buffer((plane0_len + meta_len) as usize, Storage::Private)
        .unwrap();
    let plane0 = image.view(0, plane0_len as usize).unwrap();
    let meta = image.view(plane0_len as usize, meta_len as usize).unwrap();

    let input_bits = input_row(k as usize);
    let input = device.buffer_with(&input_bits).unwrap();
    let output = device.buffer_with(&vec![f32::NAN; rows as usize]).unwrap();
    // Unsplit: the partials and counters are never touched.
    let unused: Buffer = device.buffer_with(&[0u32; 4]).unwrap();

    let repack = GgufRepackParams {
        rows,
        input_size: k,
        fmt: FMT_Q8_0,
        src_row_bytes: row_bytes,
        dst_plane1: plane0_len,
        dst_meta: plane0_len,
    };
    let column = GgufColumnParams {
        rows: 1,
        input_size: k,
        out_stride: rows,
        out_offset: 0,
        format: FMT_Q8_0,
        splits: 1,
    };
    let mut graph = CommandGraph::new();
    graph.push(Dispatch {
        pipeline: PipelineKey::new("gguf_repack_apple7_8"),
        buffers: vec![source, image.clone()],
        params: Some(Dispatch::params_bytes(&repack)),
        addressed: Vec::new(),
        grid: Grid::Threadgroups(Size3::linear((rows * groups).div_ceil(64))),
        threads_per_group: Size3::linear(64),
    });
    graph.push(Dispatch {
        // Function constants 0..2: the formats the pipeline decodes.
        pipeline: PipelineKey::with_constants("gguf_column_a_f32", vec![FMT_Q8_0; 3]),
        buffers: vec![
            input,
            plane0.clone(),
            plane0,
            meta,
            output.clone(),
            unused.clone(),
            unused,
        ],
        params: Some(Dispatch::params_bytes(&column)),
        addressed: Vec::new(),
        grid: Grid::Threadgroups(Size3 {
            x: rows / COLUMN_COLUMNS,
            y: 1,
            z: 1,
        }),
        threads_per_group: Size3::linear(COLUMN_THREADS),
    });
    device.run(&graph).unwrap();
    let gpu: Vec<f32> = output.read().unwrap();

    let dense = dequantize_to_vec(TensorType::Q8_0, weights).unwrap();
    let x: Vec<f64> = input_bits
        .iter()
        .map(|&b| f64::from(bf16_value(b)))
        .collect();
    let mut worst = 0.0f64;
    for (r, &got) in gpu.iter().enumerate() {
        let w = &dense[r * k as usize..(r + 1) * k as usize];
        let (sum, magnitude) = w.iter().zip(&x).fold((0.0, 0.0), |(s, m), (&w, &x)| {
            (s + f64::from(w) * x, m + (f64::from(w) * x).abs())
        });
        // fp32 accumulation over K terms: a bound relative to the sum of magnitudes.
        let error = (f64::from(got) - sum).abs() / magnitude.max(f64::MIN_POSITIVE);
        worst = worst.max(error);
        assert!(
            error < 1e-4,
            "{}: row {r}: gpu {got}, cpu {sum}, relative error {error:e}",
            info.name
        );
    }
    eprintln!(
        "{} [{rows} x {k}]: worst relative error {worst:e}",
        info.name
    );
}
