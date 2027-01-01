//! What holds a published model: a GGUF or a folder of safetensors.

use std::path::Path;

use splash_gguf::{GgufFile, Metadata};

use crate::glimmer::checkpoint::Checkpoint;
use crate::{ModelError, Result};

pub enum ModelFile {
    Gguf(GgufFile),
    /// A folder of safetensors, which only Muse Glimmer comes in.
    Checkpoint(Checkpoint),
}

impl ModelFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if path.is_dir() {
            Ok(Self::Checkpoint(Checkpoint::open(path)?))
        } else {
            Ok(Self::Gguf(GgufFile::open(path)?))
        }
    }

    pub fn metadata(&self) -> &Metadata {
        match self {
            Self::Gguf(file) => &file.header().metadata,
            Self::Checkpoint(checkpoint) => &checkpoint.metadata,
        }
    }

    /// The GGUF of a family that comes in nothing else.
    pub fn gguf(&self) -> Result<&GgufFile> {
        match self {
            Self::Gguf(file) => Ok(file),
            Self::Checkpoint(_) => {
                let refused = "a folder of safetensors, not a GGUF".to_owned();
                Err(ModelError::Unsupported(refused))
            }
        }
    }
}
