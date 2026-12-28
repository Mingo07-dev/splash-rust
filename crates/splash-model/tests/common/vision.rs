//! What the tests on Muse Glimmer's vision tower share.

use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_model::vision::Dimensions;
use splash_model::vision::weights::TowerWeights;

pub fn projector_path() -> String {
    std::env::var("SPLASH_RUST_GLIMMER_MMPROJ").expect("set SPLASH_RUST_GLIMMER_MMPROJ")
}

/// The projector's file.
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

    pub fn weights(&self) -> TowerWeights {
        TowerWeights::load(&self.device, &self.file, &self.dims).unwrap()
    }
}
