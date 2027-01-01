//! The tower's weights in GPU buffers.

use splash_gguf::GgufFile;
use splash_metal::{Buffer, Device};

use super::Dimensions;
use super::dimensions::PATCH_COLUMNS;
use crate::Result;
use crate::vision::CHANNELS;
use crate::vision::weights::{DenseWeights, Loader, PATCH, Role, Wanted, check_tensors, weight};

#[derive(Clone, Debug)]
pub struct BlockWeights {
    /// fp32, as all of the tower's norms.
    pub attention_norm: Buffer,
    /// The queries' outputs, then the keys'.
    pub query_key: DenseWeights,
    pub value: DenseWeights,
    pub output: DenseWeights,
    pub mlp_norm: Buffer,
    /// The gate's outputs, then those it lets through.
    pub gate_up: DenseWeights,
    pub down: DenseWeights,
}

#[derive(Clone, Debug)]
pub struct TowerWeights {
    pub patch: DenseWeights,
    pub input_norm: Buffer,
    pub blocks: Vec<BlockWeights>,
    pub merger_norm: Buffer,
    /// From a square's patches to one row, and to the text model's in two steps.
    pub projector: [DenseWeights; 3],
    /// The row that ends one of the picture's, bf16.
    pub line_break: Buffer,
}

impl TowerWeights {
    /// The weights of a projector whose metadata gave `dims`; an error names
    /// the first tensor that is not the tower's.
    pub fn load(device: &Device, file: &GgufFile, dims: &Dimensions) -> Result<Self> {
        check_tensors(file.tensors(), &wanted(dims))?;
        let loader = Loader { device, file };
        let blocks = (0..dims.blocks).map(|index| block(&loader, index));
        let [merge, up, down] = PROJECTOR.map(|prefix| loader.dense(&[prefix]));
        let patch = weight(PATCH);
        Ok(Self {
            patch: loader.patch(&[&patch], dims.patch, [dims.hidden, PATCH_COLUMNS])?,
            input_norm: norm(&loader, INPUT_NORM)?,
            blocks: blocks.collect::<Result<_>>()?,
            merger_norm: norm(&loader, MERGER_NORM)?,
            projector: [merge?, up?, down?],
            line_break: loader.bf16(&loader.values(LINE_BREAK)?)?,
        })
    }
}

const INPUT_NORM: &str = "v.pre_ln";
const MERGER_NORM: &str = "mm.input_norm";
const PROJECTOR: [&str; 3] = ["mm.patch_merger", "mm.1", "mm.2"];
const LINE_BREAK: &str = "v.token_embd.img_break";

/// Every tensor of the tower.
fn wanted(d: &Dimensions) -> Vec<Wanted> {
    let mut all: Vec<Wanted> = vec![
        (
            weight(PATCH),
            vec![d.patch, d.patch, CHANNELS, d.hidden],
            Role::Values,
        ),
        (LINE_BREAK.to_owned(), vec![d.output], Role::Values),
    ];
    let blocks = 0..d.blocks;
    let norms = blocks
        .clone()
        .flat_map(|block| ["ln1", "ln2"].map(|norm| format!("v.blk.{block}.{norm}")));
    for norm in norms.chain([INPUT_NORM, MERGER_NORM].map(str::to_owned)) {
        all.push((weight(&norm), vec![d.hidden], Role::Values));
    }
    let mut matrix = |prefix: &str, rows: u32, columns: u32| {
        all.push((weight(prefix), vec![columns, rows], Role::Matrix));
    };
    for block in blocks {
        for (part, rows, columns) in [
            ("attn_q", d.hidden, d.hidden),
            ("attn_k", d.hidden, d.hidden),
            ("attn_v", d.hidden, d.hidden),
            ("attn_out", d.hidden, d.hidden),
            ("ffn_gate", d.mlp, d.hidden),
            ("ffn_up", d.mlp, d.hidden),
            ("ffn_down", d.hidden, d.mlp),
        ] {
            matrix(&format!("v.blk.{block}.{part}"), rows, columns);
        }
    }
    let [merge, up, down] = PROJECTOR;
    matrix(merge, d.hidden, d.merged());
    matrix(up, d.output, d.hidden);
    matrix(down, d.output, d.output);
    all
}

fn norm(loader: &Loader<'_>, prefix: &str) -> Result<Buffer> {
    let values = loader.values(&weight(prefix))?;
    Ok(loader.device.buffer_with(&values)?)
}

fn block(loader: &Loader<'_>, block: u32) -> Result<BlockWeights> {
    let name = |part: &str| format!("v.blk.{block}.{part}");
    Ok(BlockWeights {
        attention_norm: norm(loader, &name("ln1"))?,
        query_key: loader.dense(&[&name("attn_q"), &name("attn_k")])?,
        value: loader.dense(&[&name("attn_v")])?,
        output: loader.dense(&[&name("attn_out")])?,
        mlp_norm: norm(loader, &name("ln2"))?,
        gate_up: loader.dense(&[&name("ffn_gate"), &name("ffn_up")])?,
        down: loader.dense(&[&name("ffn_down")])?,
    })
}

#[cfg(test)]
mod tests {
    use splash_gguf::{TensorType, parse_header, parse_tensor_infos};

    use super::super::dimensions::NEMOCHONK;
    use super::*;
    use crate::ModelError;
    use crate::test_support::{Stored, header};

    /// The tensors of the Q8_0 projector.
    fn projector() -> Vec<Stored> {
        let stored = |(name, dims, role): Wanted| {
            let dtype = match role {
                Role::Matrix if name != "mm.patch_merger.weight" => TensorType::Q8_0,
                _ => TensorType::F32,
            };
            (name, dims.into_iter().map(u64::from).collect(), dtype)
        };
        wanted(&NEMOCHONK).into_iter().map(stored).collect()
    }

    fn check(tensors: &[Stored]) -> Result<()> {
        let (bytes, length) = header(&[], tensors);
        let index = parse_tensor_infos(&bytes, &parse_header(&bytes).unwrap(), length);
        check_tensors(&index.unwrap(), &wanted(&NEMOCHONK))
    }

    #[test]
    fn the_projectors_tensors_are_the_towers() {
        let tensors = projector();
        assert_eq!(tensors.len(), 277);
        check(&tensors).unwrap();
    }

    #[test]
    fn a_tensor_that_is_missing_of_another_shape_or_one_too_many_is_named() {
        let name = "v.blk.29.ffn_gate.weight";
        let mut tensors = projector();
        let at = tensors.iter().position(|(n, ..)| n == name).unwrap();
        tensors[at].1[1] -= 32;
        let error = check(&tensors).unwrap_err();
        assert!(matches!(error, ModelError::Shape { name: n, .. } if n == name));
        tensors.remove(at);
        let error = check(&tensors).unwrap_err();
        assert!(matches!(error, ModelError::MissingTensor(n) if n == name));

        let mut tensors = projector();
        let extra = "v.blk.0.attn_q.bias";
        tensors.push((extra.to_owned(), vec![2048], TensorType::F32));
        assert!(check(&tensors).unwrap_err().to_string().contains(extra));
    }
}
