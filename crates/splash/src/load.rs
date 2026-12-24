//! What the commands that run the model begin with.

use std::hash::{BuildHasher, RandomState};
use std::path::Path;

use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_model::Result;
use splash_model::draft::Draft;
use splash_model::qwen4::graph::Model;
use splash_model::selection::RowMode;

/// The model in `file` and the draft in the folder `draft`, if any, set to
/// give the same tokens with it as without.
pub fn model<'a>(
    device: &Device,
    file: &'a GgufFile,
    draft: Option<&str>,
) -> Result<(Model<'a>, Option<Draft>)> {
    let mut model = Model::load(device, file)?;
    model.mode = RowMode::Independent;
    let draft = match draft {
        Some(folder) => Some(Draft::load(device, Path::new(folder), &model)?),
        None => None,
    };
    Ok((model, draft))
}

/// For the random numbers of a request that names no seed.
pub fn random_seed() -> u64 {
    RandomState::new().hash_one(0)
}
