//! What a family requires of a GGUF's metadata; an error names the key that
//! differs.

use splash_gguf::{Metadata, Value};

use crate::{ModelError, Result};

/// The file must be of `architecture`, whose name its keys begin with.
pub(crate) fn require_architecture(metadata: &Metadata, architecture: &str) -> Result<()> {
    let key = "general.architecture";
    let found = metadata.get_str(key)?;
    if found != Some(architecture) {
        return Err(mismatch(key, architecture, found));
    }
    Ok(())
}

pub(crate) fn require_counts(
    metadata: &Metadata,
    architecture: &str,
    counts: &[(&str, u64)],
) -> Result<()> {
    for &(key, want) in counts {
        let key = format!("{architecture}.{key}");
        let found = metadata.get_u64(&key)?;
        if found != Some(want) {
            return Err(mismatch(&key, want, found));
        }
    }
    Ok(())
}

pub(crate) fn require_float(
    metadata: &Metadata,
    architecture: &str,
    key: &str,
    want: f32,
) -> Result<()> {
    let key = format!("{architecture}.{key}");
    let found = metadata.get(&key);
    if !matches!(found, Some(Value::F32(value)) if *value == want) {
        return Err(mismatch(&key, want, found));
    }
    Ok(())
}

pub(crate) fn mismatch(
    key: &str,
    expected: impl ToString,
    found: impl std::fmt::Debug,
) -> ModelError {
    ModelError::Metadata {
        key: key.into(),
        expected: expected.to_string(),
        found: format!("{found:?}"),
    }
}
