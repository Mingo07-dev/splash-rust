//! What the tests on the vision towers share.

use std::time::Duration;

use super::read_bf16;
use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_model::vision::glimmer::Dimensions;
use splash_model::vision::glimmer::weights::TowerWeights;
use splash_model::vision::{PatchGrid, VisionTower};

pub fn projector_path() -> String {
    std::env::var("SPLASH_RUST_GLIMMER_MMPROJ").expect("set SPLASH_RUST_GLIMMER_MMPROJ")
}

/// Muse Glimmer's projector.
pub struct Projector {
    pub device: Device,
    pub file: GgufFile,
    pub dims: Dimensions,
}

impl Projector {
    pub fn open() -> Self {
        let file = GgufFile::open(projector_path()).expect("the projector opens");
        let dims = Dimensions::from_metadata(&file.header().metadata).unwrap();
        let device = Device::new().unwrap();
        Self { device, file, dims }
    }

    pub fn tower(&self) -> VisionTower {
        VisionTower::load(&self.device, &self.file).unwrap()
    }

    pub fn weights(&self) -> TowerWeights {
        TowerWeights::load(&self.device, &self.file, &self.dims).unwrap()
    }
}

/// A picture and the rows that stand for it, of `scripts/fetch-reference.sh`,
/// which a model's own code made in fp32.
pub struct Fixture {
    pub pixels: Vec<u8>,
    pub grid: PatchGrid,
    pub rows: Vec<f32>,
}

impl Fixture {
    pub fn read(model: &str) -> Self {
        const FOLDER: &str = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../reference/paperniuk-splash-1.9.1-m1.1",
            "/dev/tests/fixtures/vision-parity"
        );
        let read = |name: &str| std::fs::read(format!("{FOLDER}/{model}/{name}")).expect(name);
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
pub struct Distance {
    /// The sum of the errors over that of the values.
    relative: f64,
    /// The norm of a row's error over the mean norm of a row, at its largest.
    worst_row: f64,
}

impl Distance {
    pub fn between(got: &[f32], want: &[f32], columns: u32) -> Self {
        assert_eq!(got.len(), want.len());
        assert!(got.iter().all(|value| value.is_finite()));
        let errors: Vec<f32> = got.iter().zip(want).map(|(g, w)| g - w).collect();
        let sum = |values: &[f32]| values.iter().map(|&x| f64::from(x).abs()).sum::<f64>();
        let norms = |values: &[f32]| -> Vec<f64> {
            let rows = values.chunks_exact(columns as usize);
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

    pub fn within(&self, relative: f64, worst_row: f64) -> bool {
        self.relative <= relative && self.worst_row <= worst_row
    }
}

/// The fixture's picture in any size: waves in red, squares in green, blue from
/// left to right.
pub fn picture(grid: PatchGrid, patch: u32) -> Vec<u8> {
    let (height, width) = (grid.height() * patch, grid.width() * patch);
    let pixels = (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
    let colours = pixels.flat_map(|(x, y)| {
        let red = 127.5 + 120.0 * (y as f32 / 9.0).sin() * (x as f32 / 13.0).cos();
        let green = (x / 16 + y / 16) % 2 * 255;
        [red as u8, green as u8, (255 * x / (width - 1)) as u8]
    });
    colours.collect()
}

/// The rows of the tower on the GPU, the same bits twice.
pub fn encode_twice(
    device: &Device,
    tower: &VisionTower,
    pixels: &[u8],
    grid: PatchGrid,
) -> Vec<f32> {
    let encode = || tower.encode(device, pixels, grid).unwrap();
    let [once, again] = [encode(), encode()].map(|rows| rows.read::<u16>().unwrap());
    assert!(once == again, "another run gives other bits");
    read_bf16(&device.buffer_with(&once).unwrap())
}

/// The rows of pictures of `sizes` are finite, and no command buffer that makes
/// them keeps the display waiting. Prints what each takes of the GPU.
pub fn check_sizes(
    device: &Device,
    tower: &VisionTower,
    sizes: &[(u32, u32)],
    pixels: impl Fn(PatchGrid) -> Vec<u8>,
) {
    for &(height, width) in sizes {
        let grid = tower.grid(height, width).unwrap();
        let (rows, report) = tower.encode_reported(device, &pixels(grid), grid).unwrap();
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
}
