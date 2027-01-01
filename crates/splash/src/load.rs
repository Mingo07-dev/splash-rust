//! What the commands that run the model begin with.

use std::hash::{BuildHasher, RandomState};
use std::path::Path;

use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_model::draft::Draft;
use splash_model::glimmer::dimensions::ARCHITECTURE as GLIMMER;
use splash_model::glimmer::graph::Model as Glimmer;
use splash_model::model_file::ModelFile;
use splash_model::nemochonk::dimensions::ARCHITECTURE as NEMO_CHONK;
use splash_model::nemochonk::graph::Model as NemoChonk;
use splash_model::qwen4::dimensions::ARCHITECTURE as QWEN4;
use splash_model::qwen4::graph::Model;
use splash_model::selection::RowMode;
use splash_model::target::DraftTarget;
use splash_model::{ModelError, Result};

/// The families of models the commands run.
#[derive(Debug, PartialEq, Eq)]
pub enum Family {
    Qwen4,
    Glimmer,
    NemoChonk,
}

impl Family {
    /// That of the model in `file`.
    pub fn of(file: &ModelFile) -> Result<Self> {
        let refused = match file.metadata().get_str("general.architecture")? {
            Some(QWEN4) => return Ok(Self::Qwen4),
            Some(GLIMMER) => return Ok(Self::Glimmer),
            Some(NEMO_CHONK) => return Ok(Self::NemoChonk),
            Some(other) => format!(
                "the architecture {other} is not supported, only {QWEN4}, {GLIMMER} and {NEMO_CHONK}"
            ),
            None => "the file names no architecture".to_owned(),
        };
        Err(ModelError::Unsupported(refused))
    }
}

/// The Qwen4 model in `file` and the draft in the folder `draft`, if any, which
/// then changes no token, or how likely each is if they are drawn.
pub fn qwen4<'a>(
    device: &Device,
    file: &'a ModelFile,
    draft: Option<&str>,
) -> Result<(Model<'a>, Option<Draft>)> {
    let file = file.gguf()?;
    let mut model = Model::load(device, file)?;
    model.mode = RowMode::Independent;
    let draft = draft_of(device, file, &model, draft)?;
    Ok((model, draft))
}

/// The same of the Muse Glimmer model in `file`.
pub fn glimmer<'a>(
    device: &Device,
    file: &'a ModelFile,
    draft: Option<&str>,
) -> Result<(Glimmer<'a>, Option<Draft>)> {
    let mut model = Glimmer::load(device, file)?;
    model.mode = RowMode::Independent;
    // Its head has no narrower parts.
    let load = |folder| Draft::with_heads(device, Path::new(folder), &model, Vec::new());
    let draft = draft.map(load).transpose()?;
    Ok((model, draft))
}

/// The same of the NemoChonk model in `file`.
pub fn nemo_chonk<'a>(
    device: &Device,
    file: &'a ModelFile,
    draft: Option<&str>,
) -> Result<(NemoChonk<'a>, Option<Draft>)> {
    let file = file.gguf()?;
    let mut model = NemoChonk::load(device, file)?;
    model.mode = RowMode::Independent;
    let draft = draft_of(device, file, &model, draft)?;
    Ok((model, draft))
}

/// The draft in `folder`, if any, which must have been made for `model`, that
/// in `file`.
fn draft_of(
    device: &Device,
    file: &GgufFile,
    model: &impl DraftTarget,
    folder: Option<&str>,
) -> Result<Option<Draft>> {
    let load = |folder| Draft::load(device, Path::new(folder), file, model);
    folder.map(load).transpose()
}

/// For the random numbers of a request that names no seed.
pub fn random_seed() -> u64 {
    RandomState::new().hash_one(0)
}
