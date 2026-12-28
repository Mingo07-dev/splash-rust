//! The weights of Muse Glimmer's vision tower as the kernels read them,
//! against the projector's stored rows.
//!
//! Run: `SPLASH_RUST_GLIMMER_MMPROJ=<path> cargo test -p splash-model --release --test vision_weights -- --ignored --nocapture --test-threads=1`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::io::Read;

use common::vision::{Projector, projector_path};
use common::{BF16_ERROR, assert_projects, project, read_bf16, sample, stored};
use splash_gguf::{GgufError, GgufFile, TensorType};
use splash_model::reference;
use splash_model::selection::RowMode;
use splash_model::vision::weights::{DenseWeights, Matrix};

#[test]
#[ignore = "needs SPLASH_RUST_GLIMMER_MMPROJ"]
fn the_projector_takes_as_much_memory_as_its_file() {
    let projector = Projector::open();
    let before = projector.device.allocated_size();
    let weights = projector.weights();
    let loaded = (projector.device.allocated_size() - before) as f64 / f64::from(1 << 30);
    println!("{} blocks, {loaded:.3} GiB", weights.blocks.len());
    assert!((loaded / 1.55 - 1.0).abs() < 0.02, "{loaded} GiB");
}

#[test]
#[ignore = "needs SPLASH_RUST_GLIMMER_MMPROJ"]
fn a_patch_times_the_loaded_matrix_is_the_sum_of_its_frames() {
    const PIXELS: usize = 14 * 14;
    const VALUES: usize = 3 * PIXELS;
    let projector = Projector::open();
    let patch = projector.weights().patch;
    let Matrix::Floats(matrix) = &patch.matrix else {
        panic!("the patch matrix is of floats");
    };
    let frames = ["v.patch_embd.weight", "v.patch_embd.weight.1"]
        .map(|name| stored(&projector.file, name, VALUES, 0..1536));
    let pixels = sample(1, VALUES, 1.0);
    let mut row: Vec<f32> = pixels
        .chunks(PIXELS)
        .flat_map(|c| [c, c].concat())
        .collect();
    row.resize(patch.columns as usize, 0.0);
    let joint = reference::project(&row, &read_bf16(matrix), row.len());
    let [one, other] = frames.map(|frame| reference::project(&pixels, &frame, VALUES));
    assert_eq!(joint.len(), 1536);
    for (joint, (one, other)) in joint.iter().zip(one.iter().zip(&other)) {
        let error = (joint.0 - (one.0 + other.0)).abs();
        assert!(error <= 1e-6 * joint.1, "{joint:?}, {one:?} and {other:?}");
    }
}

/// Checks a quantized projection of a block on the decode and the prefill
/// tiles against the stored rows of its `tensors`.
fn check_planes(projector: &Projector, weights: &DenseWeights, tensors: &[&str]) {
    let Matrix::Planes(planes) = &weights.matrix else {
        panic!("{tensors:?} are quantized");
    };
    let (rows, columns) = (weights.rows as usize, weights.columns as usize);
    let of_tensor = rows / tensors.len();
    let checked: Vec<usize> = (0..rows).step_by((rows / 200) | 1).collect();
    let dense: Vec<f32> = checked
        .iter()
        .flat_map(|&row| {
            let name = tensors[row / of_tensor];
            let row = row % of_tensor;
            stored(&projector.file, name, columns, row..row + 1)
        })
        .collect();
    for (mode, count) in [
        (RowMode::Shared, 1),
        (RowMode::Independent, 8),
        (RowMode::Shared, 100),
    ] {
        let input = sample(count, columns, 1.0);
        let got = project(
            &projector.device,
            mode,
            &[planes],
            &input,
            None,
            count as u32,
            TensorType::BF16,
            weights.rows,
        );
        let label = format!("{}, {count} rows", planes.format.name);
        assert_projects(&label, &got, &input, &dense, rows, &checked, BF16_ERROR);
        println!("{label}: as stored");
    }
}

#[test]
#[ignore = "needs SPLASH_RUST_GLIMMER_MMPROJ"]
fn a_blocks_planes_hold_the_stored_rows() {
    let projector = Projector::open();
    let block = &projector.weights().blocks[17];
    let name = |part: &str| format!("v.blk.17.{part}.weight");
    let (query, key) = (name("attn_q"), name("attn_k"));
    check_planes(&projector, &block.query_key, &[&query, &key]);
    check_planes(&projector, &block.value, &[&name("attn_v")]);
    check_planes(&projector, &block.down, &[&name("ffn_down")]);
}

#[test]
#[ignore = "needs SPLASH_RUST_GLIMMER_MMPROJ"]
fn a_projector_cut_short_does_not_open() {
    let mut start = Vec::new();
    let file = std::fs::File::open(projector_path()).unwrap();
    file.take(8 << 20).read_to_end(&mut start).unwrap();
    let cut = std::env::temp_dir().join(format!("splash-model-{}-cut.gguf", std::process::id()));
    // In its data, in its table of tensors, and in its metadata.
    for length in [start.len(), 40_000, 100] {
        std::fs::write(&cut, &start[..length]).unwrap();
        let error = GgufFile::open(&cut).unwrap_err();
        println!("{length} bytes: {error}");
        let in_data = matches!(error, GgufError::TensorOutOfBounds { .. });
        assert_eq!(in_data, length == start.len());
    }
    std::fs::remove_file(&cut).unwrap();
}
