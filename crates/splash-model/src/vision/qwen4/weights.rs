//! The tower's weights in GPU buffers.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/model/VisionPreparation.cpp (Apache-2.0; see NOTICE).

use splash_gguf::GgufFile;
use splash_metal::{Buffer, Device};

use super::Dimensions;
use super::dimensions::MLP_COLUMNS;
use crate::Result;
use crate::vision::CHANNELS;
use crate::vision::weights::{
    DenseWeights, FRAMES, LayerNormWeights, Loader, Matrix, PATCH, Role, Wanted, bias,
    check_tensors, weight,
};

#[derive(Clone, Debug)]
pub struct BlockWeights {
    pub attention_norm: LayerNormWeights,
    /// The queries' outputs, then the keys' and the values'.
    pub query_key_value: DenseWeights,
    pub output: DenseWeights,
    pub mlp_norm: LayerNormWeights,
    /// To [`MLP_COLUMNS`].
    pub up: DenseWeights,
    pub down: DenseWeights,
}

#[derive(Clone, Debug)]
pub struct TowerWeights {
    /// Of each colour, a patch's pixels in each frame.
    pub patch: DenseWeights,
    /// The learned position of each cell of the table, bf16.
    pub positions: Buffer,
    pub blocks: Vec<BlockWeights>,
    pub output_norm: LayerNormWeights,
    pub projector: [DenseWeights; 2],
}

impl TowerWeights {
    /// The weights of a projector whose metadata gave `dims`; an error names
    /// the first tensor that is not the tower's.
    pub fn load(device: &Device, file: &GgufFile, dims: &Dimensions) -> Result<Self> {
        check_tensors(file.tensors(), &wanted(dims))?;
        let loader = Loader { device, file };
        let blocks = (0..dims.blocks).map(|index| block(&loader, dims, index));
        let [up, down] = PROJECTOR.map(|prefix| loader.dense(&[prefix]));
        Ok(Self {
            patch: loader.patch(&FRAMES, dims.patch, [dims.hidden, dims.patch_values()])?,
            positions: loader.bf16(&loader.values(POSITIONS)?)?,
            blocks: blocks.collect::<Result<_>>()?,
            output_norm: loader.norm(OUTPUT_NORM)?,
            projector: [up?, down?],
        })
    }
}

const POSITIONS: &str = "v.position_embd.weight";
const OUTPUT_NORM: &str = "v.post_ln";
const PROJECTOR: [&str; 2] = ["mm.0", "mm.2"];

/// Every tensor of the tower, all of floats.
fn wanted(d: &Dimensions) -> Vec<Wanted> {
    let mut all: Vec<Wanted> = Vec::new();
    let mut add = |name: String, dims: Vec<u32>| all.push((name, dims, Role::Values));
    for frame in FRAMES {
        add(frame.to_owned(), vec![d.patch, d.patch, CHANNELS, d.hidden]);
    }
    add(bias(PATCH), vec![d.hidden]);
    add(POSITIONS.to_owned(), vec![d.hidden, d.table * d.table]);
    let blocks = 0..d.blocks;
    let norms = blocks
        .clone()
        .flat_map(|block| ["ln1", "ln2"].map(|norm| format!("v.blk.{block}.{norm}")));
    for norm in norms.chain([OUTPUT_NORM.to_owned()]) {
        add(weight(&norm), vec![d.hidden]);
        add(bias(&norm), vec![d.hidden]);
    }
    let mut dense = |prefix: &str, rows: u32, columns: u32| {
        add(weight(prefix), vec![columns, rows]);
        add(bias(prefix), vec![rows]);
    };
    for block in blocks {
        for (part, rows, columns) in [
            ("attn_qkv", 3 * d.hidden, d.hidden),
            ("attn_out", d.hidden, d.hidden),
            ("ffn_up", d.mlp, d.hidden),
            ("ffn_down", d.hidden, d.mlp),
        ] {
            dense(&format!("v.blk.{block}.{part}"), rows, columns);
        }
    }
    let [up, down] = PROJECTOR;
    dense(up, d.merged(), d.merged());
    dense(down, d.output, d.merged());
    all
}

fn block(loader: &Loader<'_>, dims: &Dimensions, block: u32) -> Result<BlockWeights> {
    let name = |part: &str| format!("v.blk.{block}.{part}");
    Ok(BlockWeights {
        attention_norm: loader.norm(&name("ln1"))?,
        query_key_value: loader.dense(&[&name("attn_qkv")])?,
        output: loader.dense(&[&name("attn_out")])?,
        mlp_norm: loader.norm(&name("ln2"))?,
        up: padded(
            loader,
            &name("ffn_up"),
            [dims.mlp, dims.hidden],
            [MLP_COLUMNS, dims.hidden],
        )?,
        down: padded(
            loader,
            &name("ffn_down"),
            [dims.hidden, dims.mlp],
            [dims.hidden, MLP_COLUMNS],
        )?,
    })
}

/// The projection `prefix` of `stored` rows and columns with zeros after them
/// up to `padded` ones.
fn padded(
    loader: &Loader<'_>,
    prefix: &str,
    stored: [u32; 2],
    padded: [u32; 2],
) -> Result<DenseWeights> {
    let matrix = with_zeros(&loader.values(&weight(prefix))?, stored, padded);
    let mut offsets = loader.values(&bias(prefix))?;
    offsets.resize(padded[0] as usize, 0.0);
    Ok(DenseWeights {
        rows: padded[0],
        columns: padded[1],
        matrix: Matrix::Floats(loader.bf16(&matrix)?),
        bias: loader.bf16(&offsets)?,
    })
}

fn with_zeros(matrix: &[f32], [_, columns]: [u32; 2], [rows, width]: [u32; 2]) -> Vec<f32> {
    let mut all = vec![0.0; rows as usize * width as usize];
    let to = all.chunks_exact_mut(width as usize);
    for (to, row) in to.zip(matrix.chunks_exact(columns as usize)) {
        to[..row.len()].copy_from_slice(row);
    }
    all
}

#[cfg(test)]
mod tests {
    use splash_gguf::{TensorType, parse_header, parse_tensor_infos};

    use super::super::dimensions::QWEN4;
    use super::*;
    use crate::ModelError;
    use crate::test_support::{Stored, header};

    /// The tensors of the bf16 projector.
    fn projector() -> Vec<Stored> {
        let stored = |(name, dims, _): Wanted| {
            let dtype = match dims.len() {
                2 if !name.starts_with("v.position") => TensorType::BF16,
                _ => TensorType::F32,
            };
            (name, dims.into_iter().map(u64::from).collect(), dtype)
        };
        wanted(&QWEN4).into_iter().map(stored).collect()
    }

    fn check(tensors: &[Stored]) -> Result<()> {
        let (bytes, length) = header(&[], tensors);
        let index = parse_tensor_infos(&bytes, &parse_header(&bytes).unwrap(), length);
        check_tensors(&index.unwrap(), &wanted(&QWEN4))
    }

    #[test]
    fn the_projectors_tensors_are_the_towers() {
        let tensors = projector();
        assert_eq!(tensors.len(), 334);
        check(&tensors).unwrap();
    }

    #[test]
    fn a_tensor_that_is_missing_or_quantized_is_named() {
        for name in ["v.patch_embd.bias", "v.blk.26.attn_qkv.bias", "mm.2.weight"] {
            let mut tensors = projector();
            let at = tensors.iter().position(|(n, ..)| n == name).unwrap();
            tensors[at].2 = TensorType::Q8_0;
            let error = check(&tensors).unwrap_err();
            assert!(matches!(error, ModelError::TensorType { name: n, .. } if n == name));
            tensors.remove(at);
            let error = check(&tensors).unwrap_err();
            assert!(matches!(error, ModelError::MissingTensor(n) if n == name));
        }
    }

    #[test]
    fn a_matrix_grows_by_zeros_at_its_ends() {
        let matrix = [1.0, 2.0, 3.0, 4.0];
        let wide = with_zeros(&matrix, [2, 2], [2, 3]);
        assert_eq!(wide, [1.0, 2.0, 0.0, 3.0, 4.0, 0.0]);
        let long = with_zeros(&matrix, [2, 2], [3, 2]);
        assert_eq!(long, [1.0, 2.0, 3.0, 4.0, 0.0, 0.0]);
    }
}
