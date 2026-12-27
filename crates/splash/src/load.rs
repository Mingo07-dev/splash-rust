//! What the commands that run the model begin with.

use std::hash::{BuildHasher, RandomState};
use std::path::Path;

use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_model::draft::Draft;
use splash_model::qwen4::dimensions::ARCHITECTURE as QWEN4;
use splash_model::qwen4::graph::Model;
use splash_model::selection::RowMode;
use splash_model::{ModelError, Result};

/// The families of models the commands run.
pub enum Family {
    Qwen4,
}

impl Family {
    /// That of the model in `file`.
    pub fn of(file: &GgufFile) -> Result<Self> {
        let refused = match file.header().metadata.get_str("general.architecture")? {
            Some(QWEN4) => return Ok(Self::Qwen4),
            Some(other) => format!("the architecture {other} is not supported, only {QWEN4}"),
            None => "the file names no architecture".to_owned(),
        };
        Err(ModelError::Unsupported(refused))
    }
}

/// The Qwen4 model in `file` and the draft in the folder `draft`, if any, which
/// then changes no token, or how likely each is if they are drawn.
pub fn qwen4<'a>(
    device: &Device,
    file: &'a GgufFile,
    draft: Option<&str>,
) -> Result<(Model<'a>, Option<Draft>)> {
    let mut model = Model::load(device, file)?;
    model.mode = RowMode::Independent;
    let draft = match draft {
        Some(folder) => Some(Draft::load(device, Path::new(folder), file, &model)?),
        None => None,
    };
    Ok((model, draft))
}

/// For the random numbers of a request that names no seed.
pub fn random_seed() -> u64 {
    RandomState::new().hash_one(0)
}
