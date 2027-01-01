//! The tower's weights in GPU buffers.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/model/MuseGlimmerVision.cpp (Apache-2.0; see NOTICE).

use splash_gguf::GgufFile;
use splash_metal::{Buffer, Device};

use super::Dimensions;
use super::dimensions::PATCH_COLUMNS;
use crate::Result;
use crate::vision::CHANNELS;
use crate::vision::weights::{
    DenseWeights, FRAMES, LayerNormWeights, Loader, Role, Wanted, bias, check_tensors, weight,
};

#[derive(Clone, Debug)]
pub struct BlockWeights {
    pub attention_norm: LayerNormWeights,
    /// The queries' outputs, then the keys'.
    pub query_key: DenseWeights,
    pub value: DenseWeights,
    pub output: DenseWeights,
    pub mlp_norm: LayerNormWeights,
    pub up: DenseWeights,
    pub down: DenseWeights,
}

#[derive(Clone, Debug)]
pub struct TowerWeights {
    /// From [`PATCH_COLUMNS`]: of each colour, a patch's pixels in each frame.
    pub patch: DenseWeights,
    /// The learned position of each cell of a window, bf16.
    pub positions: Buffer,
    pub input_norm: LayerNormWeights,
    pub blocks: Vec<BlockWeights>,
    pub output_norm: LayerNormWeights,
    pub projector: [DenseWeights; 3],
}

impl TowerWeights {
    /// The weights of a projector whose metadata gave `dims`; an error names
    /// the first tensor that is not the tower's.
    pub fn load(device: &Device, file: &GgufFile, dims: &Dimensions) -> Result<Self> {
        check_tensors(file.tensors(), &wanted(dims))?;
        let loader = Loader { device, file };
        let [up, hidden, down] = PROJECTOR.map(|prefix| loader.dense(&[prefix]));
        let blocks = (0..dims.blocks).map(|index| block(&loader, index));
        Ok(Self {
            patch: loader.patch(&FRAMES, dims.patch, [dims.hidden, PATCH_COLUMNS])?,
            positions: loader.bf16(&loader.values(POSITIONS)?)?,
            input_norm: loader.norm(INPUT_NORM)?,
            blocks: blocks.collect::<Result<_>>()?,
            output_norm: loader.norm(OUTPUT_NORM)?,
            projector: [up?, hidden?, down?],
        })
    }
}

const POSITIONS: &str = "v.position_embd.weight";
const INPUT_NORM: &str = "v.pre_ln";
const OUTPUT_NORM: &str = "v.post_ln";
const PROJECTOR: [&str; 3] = ["mm.0", "mm.1", "mm.2"];

/// Every tensor of the tower.
fn wanted(d: &Dimensions) -> Vec<Wanted> {
    let mut all = Vec::new();
    for frame in FRAMES {
        let dims = vec![d.patch, d.patch, CHANNELS, d.hidden];
        all.push((frame.to_owned(), dims, Role::Values));
    }
    let positions = vec![d.hidden, d.window * d.window];
    all.push((POSITIONS.to_owned(), positions, Role::Values));
    let mut norm = |prefix: &str| {
        for name in [weight(prefix), bias(prefix)] {
            all.push((name, vec![d.hidden], Role::Values));
        }
    };
    norm(INPUT_NORM);
    norm(OUTPUT_NORM);
    for block in 0..d.blocks {
        norm(&format!("v.blk.{block}.ln1"));
        norm(&format!("v.blk.{block}.ln2"));
    }
    for block in 0..d.blocks {
        for (name, rows, columns) in [
            ("attn_q", d.hidden, d.hidden),
            ("attn_k", d.hidden, d.hidden),
            ("attn_v", d.hidden, d.hidden),
            ("attn_out", d.hidden, d.hidden),
            ("ffn_up", d.mlp, d.hidden),
            ("ffn_down", d.hidden, d.mlp),
        ] {
            let prefix = format!("v.blk.{block}.{name}");
            all.push((weight(&prefix), vec![columns, rows], Role::Matrix));
            all.push((bias(&prefix), vec![rows], Role::Bias));
        }
    }
    let widths = [d.merged(), d.projector, d.projector, d.output];
    for (prefix, ends) in PROJECTOR.iter().zip(widths.windows(2)) {
        all.push((weight(prefix), ends.to_vec(), Role::Matrix));
    }
    all
}

fn block(loader: &Loader<'_>, block: u32) -> Result<BlockWeights> {
    let name = |part: &str| format!("v.blk.{block}.{part}");
    let dense = |part: &str| loader.dense(&[&name(part)]);
    Ok(BlockWeights {
        attention_norm: loader.norm(&name("ln1"))?,
        query_key: loader.dense(&[&name("attn_q"), &name("attn_k")])?,
        value: dense("attn_v")?,
        output: dense("attn_out")?,
        mlp_norm: loader.norm(&name("ln2"))?,
        up: dense("ffn_up")?,
        down: dense("ffn_down")?,
    })
}

#[cfg(test)]
mod tests {
    use splash_gguf::{TensorType, parse_header, parse_tensor_infos};

    use super::super::dimensions::MUSE_GLIMMER;
    use super::*;
    use crate::ModelError;
    use crate::test_support::{Stored, header};

    /// The tensors of the INT4 projector.
    fn projector() -> Vec<Stored> {
        let stored = |(name, dims, role): (String, Vec<u32>, Role)| {
            let int8 = ["attn_v", "ffn_down"]
                .iter()
                .any(|part| name.contains(part));
            let dtype = match role {
                Role::Matrix if name.starts_with("mm.") => TensorType::BF16,
                Role::Matrix if int8 => TensorType::Q8_0,
                Role::Matrix => TensorType::Q4_1,
                Role::Values | Role::Bias => TensorType::F32,
            };
            (name, dims.into_iter().map(u64::from).collect(), dtype)
        };
        wanted(&MUSE_GLIMMER).into_iter().map(stored).collect()
    }

    fn check(tensors: &[Stored]) -> Result<()> {
        let (bytes, length) = header(&[], tensors);
        let index = parse_tensor_infos(&bytes, &parse_header(&bytes).unwrap(), length);
        check_tensors(&index.unwrap(), &wanted(&MUSE_GLIMMER))
    }

    fn place(tensors: &[Stored], name: &str) -> usize {
        tensors.iter().position(|(n, ..)| n == name).expect(name)
    }

    #[test]
    fn the_projectors_tensors_are_the_towers() {
        let tensors = projector();
        assert_eq!(tensors.len(), 810);
        check(&tensors).unwrap();
    }

    #[test]
    fn a_tensor_that_is_missing_is_named_but_for_a_bias() {
        // One patch tensor: the frames in one, as other converters leave them.
        for name in ["v.patch_embd.weight.1", "v.blk.49.ln2.bias", "mm.1.weight"] {
            let mut tensors = projector();
            tensors.remove(place(&tensors, name));
            let error = check(&tensors).unwrap_err();
            assert!(matches!(error, ModelError::MissingTensor(n) if n == name));
        }
        let mut tensors = projector();
        tensors.remove(place(&tensors, "v.blk.7.attn_k.bias"));
        check(&tensors).unwrap();
    }

    #[test]
    fn a_tensor_of_another_shape_is_named() {
        for (name, dims) in [
            // As many values, but other rows.
            ("v.blk.3.ffn_up.weight", vec![8960, 1536]),
            ("v.position_embd.weight", vec![1024, 1536]),
            ("v.patch_embd.weight", vec![588, 1536]),
            ("v.post_ln.weight", vec![1536, 1, 2]),
        ] {
            let mut tensors = projector();
            let at = place(&tensors, name);
            tensors[at].1 = dims;
            let error = check(&tensors).unwrap_err();
            assert!(matches!(error, ModelError::Shape { name: n, .. } if n == name));
        }
    }

    #[test]
    fn a_tensor_of_a_type_the_kernels_do_not_read_is_named() {
        for (name, dtype) in [
            ("v.blk.0.attn_q.weight", TensorType::Q4_0),
            ("v.blk.0.ffn_up.weight", TensorType::Q4_K),
            ("v.position_embd.weight", TensorType::Q8_0),
            ("v.blk.0.attn_q.bias", TensorType::Q8_0),
        ] {
            let mut tensors = projector();
            let at = place(&tensors, name);
            tensors[at].2 = dtype;
            let error = check(&tensors).unwrap_err();
            assert!(matches!(error, ModelError::TensorType { name: n, .. } if n == name));
        }
    }

    #[test]
    fn a_tensor_the_tower_does_not_use_is_named() {
        let mut tensors = projector();
        let dims = vec![1536];
        tensors.push(("v.class_embd".to_owned(), dims, TensorType::F32));
        let error = check(&tensors).unwrap_err().to_string();
        assert!(error.contains("v.class_embd"), "{error}");
    }
}
