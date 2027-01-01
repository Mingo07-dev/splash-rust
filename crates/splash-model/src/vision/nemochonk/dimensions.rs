//! The tower's fixed dimensions and their check against a projector's GGUF.

use splash_gguf::{Metadata, Value};

use crate::Result;
use crate::metadata::{mismatch, require_architecture, require_counts, require_float};
use crate::vision::CHANNELS;
use crate::vision::metadata::ARCHITECTURE;

#[derive(Clone, Debug, PartialEq)]
pub struct Dimensions {
    pub blocks: u32,
    pub hidden: u32,
    /// Of the gate and of what it lets through, each.
    pub mlp: u32,
    pub heads: u32,
    pub head: u32,
    /// Pixels of a patch's side.
    pub patch: u32,
    /// Patches of the side of the square that one row for the text model
    /// stands for.
    pub merge: u32,
    /// Pixels of a picture's side at most.
    pub side: u32,
    /// Columns of the text model.
    pub output: u32,
    pub norm_epsilon: f32,
    pub rope_theta: f32,
    /// Of the pixels from 0 to 1.
    pub mean: [f32; 3],
    pub deviation: [f32; 3],
}

/// What a projector's GGUF names as its tower.
pub const PROJECTOR_TYPE: &str = "pixtral";

/// Values of a patch's row: its pixels, then zeros up to what the projections
/// take.
pub const PATCH_COLUMNS: u32 = 640;

/// The tower of NemoChonk Nano.
pub const NEMOCHONK: Dimensions = Dimensions {
    blocks: 30,
    hidden: 2048,
    mlp: 6144,
    heads: 16,
    head: 128,
    patch: 14,
    merge: 2,
    side: 1540,
    output: 3072,
    norm_epsilon: 1e-5,
    rope_theta: 1e4,
    mean: [0.481_454_67, 0.457_827_5, 0.408_210_72],
    deviation: [0.268_629_55, 0.261_302_6, 0.275_777_1],
};

impl Dimensions {
    /// The dimensions of a projector of this tower; an error names the first
    /// key that differs from them.
    pub fn from_metadata(metadata: &Metadata) -> Result<Self> {
        let d = NEMOCHONK;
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
            ("vision.image_size", d.side),
        ]
        .map(|(key, count)| (key, u64::from(count)));
        require_counts(metadata, ARCHITECTURE, &counts)?;
        let key = "vision.attention.layer_norm_epsilon";
        require_float(metadata, ARCHITECTURE, key, d.norm_epsilon)?;
        require_float(metadata, ARCHITECTURE, "rope.freq_base", d.rope_theta)?;
        require_colours(metadata, "clip.vision.image_mean", d.mean)?;
        require_colours(metadata, "clip.vision.image_std", d.deviation)?;
        let key = "clip.use_silu";
        match metadata.get(key) {
            Some(Value::Bool(true)) => Ok(d),
            found => Err(mismatch(key, true, found)),
        }
    }

    /// Values of a patch: its pixels, colour by colour.
    pub fn patch_values(&self) -> u32 {
        CHANNELS * self.patch * self.patch
    }

    /// Columns of a merged square of patches.
    pub fn merged(&self) -> u32 {
        self.hidden * self.merge * self.merge
    }
}

fn require_colours(metadata: &Metadata, key: &str, want: [f32; 3]) -> Result<()> {
    let found = metadata.get(key);
    let same = |values: &[Value]| values.iter().eq(want.map(Value::F32).iter());
    if !found.and_then(Value::as_array).is_some_and(same) {
        return Err(mismatch(key, format!("{want:?}"), found));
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
            ("clip.projector_type", Entry::Text("pixtral")),
            ("clip.vision.projection_dim", Entry::U32(3072)),
            ("clip.vision.patch_size", Entry::U32(14)),
            ("clip.vision.embedding_length", Entry::U32(2048)),
            ("clip.vision.feed_forward_length", Entry::U32(6144)),
            ("clip.vision.block_count", Entry::U32(30)),
            ("clip.vision.attention.head_count", Entry::U32(16)),
            ("clip.vision.spatial_merge_size", Entry::U32(2)),
            ("clip.vision.image_size", Entry::U32(1540)),
            ("clip.vision.attention.layer_norm_epsilon", Entry::F32(1e-5)),
            ("clip.rope.freq_base", Entry::F32(1e4)),
            (
                "clip.vision.image_mean",
                Entry::Floats(vec![0.481_454_67, 0.457_827_5, 0.408_210_72]),
            ),
            (
                "clip.vision.image_std",
                Entry::Floats(vec![0.268_629_55, 0.261_302_6, 0.275_777_1]),
            ),
            ("clip.use_silu", Entry::Bool(true)),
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
        assert_eq!(read, NEMOCHONK);
        assert_eq!((read.patch_values(), read.merged()), (588, 8192));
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
                Entry::Text(value) => *value = "lightonocr",
                Entry::Floats(values) => values[2] = 0.5,
                Entry::Bool(value) => *value = false,
                other => unreachable!("{other:?}"),
            }
            assert_eq!(refused(&other), key);
        }
    }
}
