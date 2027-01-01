//! What the towers' projector files say alike of themselves.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/model/VisionPreparation.cpp (`requireClipMetadata`; Apache-2.0; see
//! NOTICE).

use splash_gguf::{Metadata, Value};

use crate::Result;
use crate::metadata::{mismatch, require_architecture};

/// What a projector's GGUF names as its `general.architecture`.
pub const ARCHITECTURE: &str = "clip";

/// The key under which a projector names its tower, and the name: converters
/// put it among the vision's keys or before them.
pub fn projector_type(metadata: &Metadata) -> Result<(&'static str, Option<&str>)> {
    require_architecture(metadata, ARCHITECTURE)?;
    let keys = ["clip.vision.projector_type", "clip.projector_type"];
    let named = |key| metadata.get(key).and_then(Value::as_str);
    let key = keys.into_iter().find(|key| named(key).is_some());
    let key = key.unwrap_or(keys[0]);
    Ok((key, named(key)))
}

/// The pixels are read as x / 127.5 - 1.
pub fn check_pixel_scale(metadata: &Metadata) -> Result<()> {
    for key in ["clip.vision.image_mean", "clip.vision.image_std"] {
        let found = metadata.get(key);
        let half = |value: &Value| *value == Value::F32(0.5);
        let halves = |values: &[Value]| values.len() == 3 && values.iter().all(half);
        if !found.and_then(Value::as_array).is_some_and(halves) {
            return Err(mismatch(key, "three times 0.5", found));
        }
    }
    Ok(())
}

/// The tower's activation is GELU; some converters do not say so.
pub fn check_activation(metadata: &Metadata) -> Result<()> {
    let key = "clip.use_gelu";
    match metadata.get(key) {
        None | Some(Value::Bool(true)) => Ok(()),
        Some(value) if value.as_u64() == Some(1) => Ok(()),
        found => Err(mismatch(key, true, found)),
    }
}
