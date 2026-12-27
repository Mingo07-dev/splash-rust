//! What the tests on Muse Glimmer's weights share.

use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_model::glimmer::dimensions::GLIMMER_30B;
use splash_model::glimmer::weights::WeightLoader;

pub const HIDDEN: usize = 6656;

pub struct Glimmer {
    pub device: Device,
    pub file: GgufFile,
}

impl Glimmer {
    pub fn open() -> Self {
        let path = std::env::var("SPLASH_RUST_GLIMMER_GGUF").expect("set SPLASH_RUST_GLIMMER_GGUF");
        Self {
            device: Device::new().unwrap(),
            file: GgufFile::open(&path).expect("the Glimmer GGUF opens"),
        }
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
