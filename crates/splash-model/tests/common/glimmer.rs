//! What the tests on Muse Glimmer's weights share.

use splash_gguf::{GgufFile, TensorType};
use splash_metal::Device;
use splash_model::glimmer::dimensions::GLIMMER_30B;
use splash_model::glimmer::weights::WeightLoader;
use splash_model::model_file::ModelFile;
use splash_model::planes::Planes;
use splash_model::reference;
use splash_model::selection::RowMode;

use super::{BF16_ERROR, SUM_ERROR, half_round, project, sample};

pub const HIDDEN: usize = 6656;

pub struct Glimmer {
    pub device: Device,
    /// A GGUF or a checkpoint.
    pub file: ModelFile,
}

impl Glimmer {
    pub fn open() -> Self {
        let path = std::env::var("SPLASH_RUST_GLIMMER_GGUF").expect("set SPLASH_RUST_GLIMMER_GGUF");
        Self {
            device: Device::new().unwrap(),
            file: ModelFile::open(&path).expect("Glimmer's file opens"),
        }
    }

    pub fn gguf(&self) -> &GgufFile {
        self.file.gguf().expect("a GGUF")
    }

    pub fn loader(&self) -> WeightLoader<'_> {
        WeightLoader::new(&self.device, &self.file, &GLIMMER_30B)
    }
}

/// The stored row the kernels read as row `row` of heads of 128 rows: each
/// pair's first, then the seconds.
pub fn paired(row: usize) -> usize {
    let (head, within) = (row / 128, row % 128);
    head * 128 + within / 64 + within % 64 * 2
}

/// Checks the projection by `segments` of up to 100 rows, plain and gated, at
/// some of its outputs, against the weights that `row_of` gives each of them.
/// Also that a row of a decode step does not depend on the others.
pub fn check_segments(
    device: &Device,
    name: &str,
    segments: &[&Planes],
    row_of: impl Fn(usize) -> Vec<f32>,
) {
    let outputs: usize = segments.iter().map(|s| s.rows as usize).sum();
    let columns = segments[0].columns as usize;
    let checked: Vec<usize> = (0..outputs).step_by((outputs / 300).max(1) | 1).collect();
    let dense: Vec<f32> = checked.iter().flat_map(|&output| row_of(output)).collect();
    let input = sample(100, columns, 1.0);
    let gates = sample(100, outputs, 4.0);
    let want = reference::project(&input[..32 * columns], &dense, columns);
    // The tile of more than 32 rows decodes the weights to half.
    let halves: Vec<f32> = dense.iter().map(|&w| half_round(w)).collect();
    let want_halves = reference::project(&input, &halves, columns);

    for (dtype, gated) in [
        (TensorType::F32, false),
        (TensorType::BF16, false),
        (TensorType::BF16, true),
    ] {
        let kind = format!(
            "{name} to {}{}",
            dtype.name(),
            ["", " gated"][gated as usize]
        );
        let run = |first: usize, rows: usize| {
            let input = &input[first * columns..][..rows * columns];
            let gates = gated.then(|| &gates[first * outputs..][..rows * outputs]);
            let mode = RowMode::Independent;
            let stride = outputs as u32;
            project(
                device,
                mode,
                segments,
                input,
                gates,
                rows as u32,
                dtype,
                stride,
            )
        };
        for rows in [1, 8, 32, 64, 100] {
            let got = run(0, rows);
            let want = if rows > 32 { &want_halves } else { &want };
            // The error nearest its bound, and that bound.
            let mut worst = (0.0f32, 1.0f32);
            for (row, want) in want.chunks_exact(checked.len()).take(rows).enumerate() {
                for (&output, &(value, magnitude)) in checked.iter().zip(want) {
                    let at = row * outputs + output;
                    let sum = magnitude * SUM_ERROR;
                    let (value, allowed) = match (dtype, gated) {
                        (TensorType::F32, _) => (value, sum),
                        (_, false) => (value, value.abs() * BF16_ERROR + sum),
                        (_, true) => {
                            // Rounded before the gate and after it.
                            let silu = gates[at] / (1.0 + (-gates[at]).exp());
                            let before = value.abs() * BF16_ERROR + sum;
                            let after = (value.abs() + before) * BF16_ERROR;
                            (value * silu, silu.abs() * (before + after))
                        }
                    };
                    let error = (got[at] - value).abs();
                    assert!(
                        error <= allowed,
                        "{kind}, {rows} rows: row {row}, output {output} is {}, wanted {value} ± {allowed}",
                        got[at]
                    );
                    if error * worst.1 > worst.0 * allowed {
                        worst = (error, allowed);
                    }
                }
            }
            let (error, allowed) = worst;
            println!(
                "{kind}, {rows} rows: at most {:.1e} of the bound ({error:.2e} of {allowed:.2e})",
                error / allowed
            );
            if (2..=32).contains(&rows) {
                let alone = run(rows - 1, 1);
                assert!(got.ends_with(&alone), "{kind}: row {rows} by itself");
            }
        }
    }
}
