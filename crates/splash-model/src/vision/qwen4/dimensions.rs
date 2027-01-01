//! The tower's fixed dimensions and their check against a projector's GGUF.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/ops/Vision.hpp (`VisionLayout`) and
//! runtime/model/VisionPreparation.cpp (Apache-2.0; see NOTICE).

use splash_gguf::{Metadata, Value};

use crate::Result;
use crate::metadata::{mismatch, require_architecture, require_counts, require_float};
use crate::vision::CHANNELS;
use crate::vision::metadata::{ARCHITECTURE, check_activation, check_pixel_scale};

#[derive(Clone, Debug, PartialEq)]
pub struct Dimensions {
    pub blocks: u32,
    pub hidden: u32,
    pub mlp: u32,
    pub heads: u32,
    pub head: u32,
    /// Pixels of a patch's side.
    pub patch: u32,
    /// Frames of a video a patch holds: a picture fills them all alike.
    pub frames: u32,
    /// Patches of the side of the square that one row for the text model
    /// stands for.
    pub merge: u32,
    /// Side of the table of learned positions, in patches.
    pub table: u32,
    /// Columns of the text model.
    pub output: u32,
    pub norm_epsilon: f32,
    pub rope_theta: f32,
}

/// What a projector's GGUF names as its tower.
pub const PROJECTOR_TYPE: &str = "qwen3vl_merger";

/// Outputs of an MLP's first matrix as stored: its own, then rows of zeros up
/// to whole chunks of the matrix kernels.
pub const MLP_COLUMNS: u32 = 4352;

/// The tower of Qwen4-35B-A3B.
pub const QWEN4: Dimensions = Dimensions {
    blocks: 27,
    hidden: 1152,
    mlp: 4304,
    heads: 16,
    head: 72,
    patch: 16,
    frames: 2,
    merge: 2,
    table: 48,
    output: 2048,
    norm_epsilon: 1e-6,
    rope_theta: 1e4,
};

impl Dimensions {
    /// The dimensions of a projector of this tower; an error names the first
    /// key that differs from them.
    pub fn from_metadata(metadata: &Metadata) -> Result<Self> {
        let d = QWEN4;
        require_architecture(metadata, ARCHITECTURE)?;
        let key = "clip.projector_type";
        let found = metadata.get(key);
        if found.and_then(Value::as_str) != Some(PROJECTOR_TYPE) {
            return Err(mismatch(key, PROJECTOR_TYPE, found));
        }
        let counts = [
            ("vision.projection_dim", d.output),
            ("vision.patch_size", d.patch),
            ("vision.embedding_length", d.hidden),
            ("vision.feed_forward_length", d.mlp),
            ("vision.block_count", d.blocks),
            ("vision.attention.head_count", d.heads),
            ("vision.spatial_merge_size", d.merge),
            // What the table of positions covers.
            ("vision.image_size", d.table * d.patch),
        ]
        .map(|(key, count)| (key, u64::from(count)));
        require_counts(metadata, ARCHITECTURE, &counts)?;
        let key = "vision.attention.layer_norm_epsilon";
        require_float(metadata, ARCHITECTURE, key, d.norm_epsilon)?;
        check_no_deepstack(metadata, d.blocks)?;
        check_pixel_scale(metadata)?;
        check_activation(metadata)?;
        Ok(d)
    }

    /// Values of a patch: of each colour, its frames' pixels.
    pub fn patch_values(&self) -> u32 {
        CHANNELS * self.frames * self.patch * self.patch
    }

    /// Columns of a merged square of patches.
    pub fn merged(&self) -> u32 {
        self.hidden * self.merge * self.merge
    }
}

/// No block's rows go to the text model's layers beside the last one's: the
/// file says so of each block.
fn check_no_deepstack(metadata: &Metadata, blocks: u32) -> Result<()> {
    let key = "clip.vision.is_deepstack_layers";
    let found = metadata.get(key);
    let none = |layers: &[Value]| {
        layers.len() == blocks as usize && layers.iter().all(|layer| *layer == Value::Bool(false))
    };
    if !found.and_then(Value::as_array).is_some_and(none) {
        return Err(mismatch(key, "false for every block", found));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{Entry, metadata};

    /// What the converter writes of the tower.
    fn entries() -> Vec<(&'static str, Entry)> {
        vec![
            ("general.architecture", Entry::Text("clip")),
            ("clip.projector_type", Entry::Text("qwen3vl_merger")),
            ("clip.vision.projection_dim", Entry::U32(2048)),
            ("clip.vision.patch_size", Entry::U32(16)),
            ("clip.vision.embedding_length", Entry::U32(1152)),
            ("clip.vision.feed_forward_length", Entry::U32(4304)),
            ("clip.vision.block_count", Entry::U32(27)),
            ("clip.vision.attention.head_count", Entry::U32(16)),
            ("clip.vision.spatial_merge_size", Entry::U32(2)),
            ("clip.vision.image_size", Entry::U32(768)),
            ("clip.vision.attention.layer_norm_epsilon", Entry::F32(1e-6)),
            (
                "clip.vision.is_deepstack_layers",
                Entry::Bools(vec![false; 27]),
            ),
            ("clip.vision.image_mean", Entry::Floats(vec![0.5; 3])),
            ("clip.vision.image_std", Entry::Floats(vec![0.5; 3])),
        ]
    }

    /// The key an error of metadata names.
    fn refused(entries: &[(&str, Entry)]) -> String {
        match Dimensions::from_metadata(&metadata(entries)) {
            Err(crate::ModelError::Metadata { key, .. }) => key,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_converters_metadata_is_the_towers() {
        let read = Dimensions::from_metadata(&metadata(&entries())).unwrap();
        assert_eq!(read, QWEN4);
        assert_eq!((read.patch_values(), read.merged()), (1536, 4608));
        assert_eq!(read.heads * read.head, read.hidden);
    }

    #[test]
    fn each_key_that_is_missing_or_differs_is_named() {
        for at in 0..entries().len() {
            let mut missing = entries();
            let (key, _) = missing.remove(at);
            assert_eq!(refused(&missing), key);
            let mut other = entries();
            match &mut other[at].1 {
                Entry::U32(value) => *value += 1,
                Entry::F32(value) => *value *= 1.001,
                Entry::Text(value) => *value = "qwen2vl_merger",
                Entry::Floats(values) => values[2] = 0.48,
                Entry::Bools(layers) => layers[8] = true,
                other => unreachable!("{other:?}"),
            }
            assert_eq!(refused(&other), key);
        }
    }
}
