//! The tower's fixed dimensions and their check against a projector's GGUF.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/ops/Vision.hpp (`kMuseGlimmerVisionLayout`),
//! runtime/model/MuseGlimmerVision.cpp (`requireMetadata`) and
//! VisionPreparation.cpp (`requireClipMetadata`; Apache-2.0; see NOTICE).

use splash_gguf::{Metadata, Value};

use crate::Result;
use crate::metadata::{mismatch, require_architecture, require_counts, require_float};

#[derive(Clone, Debug, PartialEq)]
pub struct Dimensions {
    pub blocks: u32,
    pub hidden: u32,
    pub mlp: u32,
    pub heads: u32,
    pub head: u32,
    /// Every `whole_image_period`-th block, and the last, attends the whole
    /// picture; the others each window alone.
    pub whole_image_period: u32,
    /// Pixels of a patch's side.
    pub patch: u32,
    /// Frames of a video a patch holds: a picture fills them all alike.
    pub frames: u32,
    /// Patches of the side of the square that one row for the text model
    /// stands for.
    pub merge: u32,
    /// Side of the table of learned positions, in patches, and of a window.
    pub window: u32,
    /// Columns between the matrices of the projector.
    pub projector: u32,
    /// Those of the text model.
    pub output: u32,
    pub norm_epsilon: f32,
    pub rope_theta: f32,
}

/// What a projector's GGUF names as its `general.architecture`.
pub const ARCHITECTURE: &str = "clip";
/// And, of the towers of that architecture, as its own.
const PROJECTOR_TYPE: &str = "muse-glimmer-1.5";

/// The colours of a pixel.
pub const CHANNELS: u32 = 3;

/// Columns of a patch's stored row: its values, then zeros up to whole chunks
/// of the matrix kernels.
pub const PATCH_COLUMNS: u32 = 1280;

/// The most patches of a picture.
pub const MAX_PATCHES: u32 = 16_384;

/// The tower of Muse-Glimmer-1.5-30B.
pub const MUSE_GLIMMER: Dimensions = Dimensions {
    blocks: 50,
    hidden: 1536,
    mlp: 8960,
    heads: 16,
    head: 96,
    whole_image_period: 4,
    patch: 14,
    frames: 2,
    merge: 2,
    window: 32,
    projector: 4096,
    output: 6656,
    norm_epsilon: 1e-5,
    rope_theta: 1e4,
};

impl Dimensions {
    /// The dimensions of a projector of this tower; an error names the first
    /// key that differs from them.
    pub fn from_metadata(metadata: &Metadata) -> Result<Self> {
        let d = MUSE_GLIMMER;
        require_architecture(metadata, ARCHITECTURE)?;
        let key = "clip.vision.projector_type";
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
            // What the table of positions covers at one a merged square.
            ("vision.image_size", d.window * d.patch * d.merge),
        ]
        .map(|(key, count)| (key, u64::from(count)));
        require_counts(metadata, ARCHITECTURE, &counts)?;
        let key = "vision.attention.layer_norm_epsilon";
        require_float(metadata, ARCHITECTURE, key, d.norm_epsilon)?;
        check_pixel_scale(metadata)?;
        check_activation(metadata)?;
        Ok(d)
    }

    pub fn attends_whole_image(&self, block: u32) -> bool {
        (block + 1).is_multiple_of(self.whole_image_period) || block + 1 == self.blocks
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

/// The pixels are read as x / 127.5 - 1.
fn check_pixel_scale(metadata: &Metadata) -> Result<()> {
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
fn check_activation(metadata: &Metadata) -> Result<()> {
    let key = "clip.use_gelu";
    match metadata.get(key) {
        None | Some(Value::Bool(true)) => Ok(()),
        Some(value) if value.as_u64() == Some(1) => Ok(()),
        found => Err(mismatch(key, true, found)),
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::test_support::{Entry, metadata};

    /// What the converter writes of the tower.
    pub(in crate::vision) fn entries() -> Vec<(&'static str, Entry)> {
        vec![
            ("general.architecture", Entry::Text("clip")),
            (
                "clip.vision.projector_type",
                Entry::Text("muse-glimmer-1.5"),
            ),
            ("clip.vision.projection_dim", Entry::U32(6656)),
            ("clip.vision.patch_size", Entry::U32(14)),
            ("clip.vision.embedding_length", Entry::U32(1536)),
            ("clip.vision.feed_forward_length", Entry::U32(8960)),
            ("clip.vision.block_count", Entry::U32(50)),
            ("clip.vision.attention.head_count", Entry::U32(16)),
            ("clip.vision.spatial_merge_size", Entry::U32(2)),
            ("clip.vision.image_size", Entry::U32(896)),
            ("clip.vision.attention.layer_norm_epsilon", Entry::F32(1e-5)),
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
        let mut entries = entries();
        let read = |entries: &[_]| Dimensions::from_metadata(&metadata(entries)).unwrap();
        assert_eq!(read(&entries), MUSE_GLIMMER);
        for gelu in [Entry::Bool(true), Entry::U32(1)] {
            entries.push(("clip.use_gelu", gelu));
            assert_eq!(read(&entries), MUSE_GLIMMER);
            entries.pop();
        }
    }

    #[test]
    fn each_key_that_is_missing_is_named() {
        for missing in 0..entries().len() {
            let mut entries = entries();
            let (key, _) = entries.remove(missing);
            assert_eq!(refused(&entries), key);
        }
    }

    #[test]
    fn each_value_that_differs_is_named() {
        for other in 0..entries().len() {
            let mut entries = entries();
            let key = entries[other].0;
            match &mut entries[other].1 {
                Entry::U32(value) => *value += 1,
                Entry::F32(value) => *value *= 1.001,
                Entry::Text(value) => *value = "muse-glimmer",
                Entry::Floats(values) => values[2] = 0.48,
                other => unreachable!("{other:?}"),
            }
            assert_eq!(refused(&entries), key);
        }
        for relu in [Entry::Bool(false), Entry::U32(0), Entry::Text("yes")] {
            let mut entries = entries();
            entries.push(("clip.use_gelu", relu));
            assert_eq!(refused(&entries), "clip.use_gelu");
        }
    }

    #[test]
    fn pixels_are_scaled_by_three_values() {
        for values in [vec![0.5; 2], vec![0.5; 4], vec![]] {
            let mut entries = entries();
            entries[11].1 = Entry::Floats(values);
            assert_eq!(refused(&entries), "clip.vision.image_mean");
        }
    }

    #[test]
    fn every_fourth_block_and_the_last_attend_the_whole_picture() {
        let d = MUSE_GLIMMER;
        let whole: Vec<u32> = (0..d.blocks)
            .filter(|&b| d.attends_whole_image(b))
            .collect();
        assert_eq!(
            (whole.len(), whole[0], whole[11], whole[12]),
            (13, 3, 47, 49)
        );
    }

    #[test]
    fn derived_widths_match_the_tensor_shapes() {
        let d = MUSE_GLIMMER;
        assert_eq!((d.patch_values(), d.merged()), (1176, 6144));
        assert_eq!(d.heads * d.head, d.hidden);
        assert!(PATCH_COLUMNS >= d.patch_values());
    }
}
