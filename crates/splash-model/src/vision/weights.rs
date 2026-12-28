//! The tower's weights in GPU buffers.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/model/MuseGlimmerVision.cpp and VisionPreparation.cpp (Apache-2.0;
//! see NOTICE). Changes: read from the projector's GGUF alone, each tensor
//! into a buffer of its own instead of an image prepared on the disk.

use std::collections::HashSet;

use splash_gguf::{GgufFile, TensorIndex, TensorInfo, TensorType, TensorView, dequantize_to_vec};
use splash_metal::{Buffer, Device};

use super::Dimensions;
use super::dimensions::{CHANNELS, PATCH_COLUMNS};
use crate::float::{bf16_bits, bf16_exact};
use crate::planes::{Planes, RowRange, TensorLoader};
use crate::{ModelError, Result};

/// A projection of `columns` inputs to `rows` outputs, with a bias each.
#[derive(Clone, Debug)]
pub struct DenseWeights {
    pub rows: u32,
    pub columns: u32,
    pub matrix: Matrix,
    /// bf16; zeros where the file has none.
    pub bias: Buffer,
}

#[derive(Clone, Debug)]
pub enum Matrix {
    /// Rows of bf16.
    Floats(Buffer),
    /// Q8_0 or Q4_1.
    Planes(Planes),
}

/// The bf16 weight and bias of a norm by mean and variance.
#[derive(Clone, Debug)]
pub struct LayerNormWeights {
    pub weight: Buffer,
    pub bias: Buffer,
}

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
        check_tensors(file.tensors(), dims)?;
        Loader { device, file, dims }.tower()
    }
}

/// How a tensor is stored, and whether it may be missing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    /// Floats.
    Values,
    /// Floats, or no tensor for zeros.
    Bias,
    /// Floats or quantized rows.
    Matrix,
}

const FRAMES: [&str; 2] = ["v.patch_embd.weight", "v.patch_embd.weight.1"];
const POSITIONS: &str = "v.position_embd.weight";
const INPUT_NORM: &str = "v.pre_ln";
const OUTPUT_NORM: &str = "v.post_ln";
const PROJECTOR: [&str; 3] = ["mm.0", "mm.1", "mm.2"];

fn weight(prefix: &str) -> String {
    format!("{prefix}.weight")
}

fn bias(prefix: &str) -> String {
    format!("{prefix}.bias")
}

/// Every tensor of the tower, its dimensions as the file has them: the
/// columns first.
fn wanted(d: &Dimensions) -> Vec<(String, Vec<u32>, Role)> {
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

/// Refuses a file that lacks a tensor of the tower, has one of another shape
/// or type, or has any more.
fn check_tensors(index: &TensorIndex, dims: &Dimensions) -> Result<()> {
    let wanted = wanted(dims);
    for (name, dims, role) in &wanted {
        match index.get(name) {
            Some(tensor) => check_tensor(tensor, dims, *role)?,
            None if *role == Role::Bias => {}
            None => return Err(ModelError::MissingTensor(name.clone())),
        }
    }
    let known: HashSet<&str> = wanted.iter().map(|(name, ..)| name.as_str()).collect();
    match index.iter().find(|t| !known.contains(t.name.as_str())) {
        Some(other) => Err(ModelError::Unsupported(format!(
            "tensor {} is not one of the vision tower's",
            other.name
        ))),
        None => Ok(()),
    }
}

fn check_tensor(tensor: &TensorInfo, dims: &[u32], role: Role) -> Result<()> {
    if !tensor
        .dims
        .iter()
        .copied()
        .eq(dims.iter().map(|&d| u64::from(d)))
    {
        return Err(ModelError::Shape {
            name: tensor.name.clone(),
            expected: format!("{dims:?}"),
            found: format!("{:?}", tensor.dims),
        });
    }
    let (taken, wanted) = match role {
        Role::Matrix => (
            is_float(tensor.dtype) || is_quantized(tensor.dtype),
            "a matrix of the vision tower",
        ),
        Role::Values | Role::Bias => (is_float(tensor.dtype), "values of the vision tower"),
    };
    if !taken {
        return Err(ModelError::TensorType {
            name: tensor.name.clone(),
            dtype: tensor.dtype.name(),
            wanted,
        });
    }
    Ok(())
}

fn is_float(dtype: TensorType) -> bool {
    matches!(dtype, TensorType::F32 | TensorType::F16 | TensorType::BF16)
}

fn is_quantized(dtype: TensorType) -> bool {
    matches!(dtype, TensorType::Q8_0 | TensorType::Q4_1)
}

/// Loads tensors that [`check_tensors`] has passed.
struct Loader<'a> {
    device: &'a Device,
    file: &'a GgufFile,
    dims: &'a Dimensions,
}

impl Loader<'_> {
    fn tower(&self) -> Result<TowerWeights> {
        let [up, hidden, down] = PROJECTOR.map(|prefix| self.dense(&[prefix]));
        let blocks = (0..self.dims.blocks).map(|block| self.block(block));
        Ok(TowerWeights {
            patch: self.patch()?,
            positions: self.bf16(&self.values(POSITIONS)?)?,
            input_norm: self.norm(INPUT_NORM)?,
            blocks: blocks.collect::<Result<_>>()?,
            output_norm: self.norm(OUTPUT_NORM)?,
            projector: [up?, hidden?, down?],
        })
    }

    fn block(&self, block: u32) -> Result<BlockWeights> {
        let name = |part: &str| format!("v.blk.{block}.{part}");
        let dense = |part: &str| self.dense(&[&name(part)]);
        Ok(BlockWeights {
            attention_norm: self.norm(&name("ln1"))?,
            query_key: self.dense(&[&name("attn_q"), &name("attn_k")])?,
            value: dense("attn_v")?,
            output: dense("attn_out")?,
            mlp_norm: self.norm(&name("ln2"))?,
            up: dense("ffn_up")?,
            down: dense("ffn_down")?,
        })
    }

    fn norm(&self, prefix: &str) -> Result<LayerNormWeights> {
        Ok(LayerNormWeights {
            weight: self.bf16(&self.values(&weight(prefix))?)?,
            bias: self.bf16(&self.values(&bias(prefix))?)?,
        })
    }

    /// The frames' tensors as one matrix.
    fn patch(&self) -> Result<DenseWeights> {
        let d = self.dims;
        let [first, second] = FRAMES.map(|frame| self.values(frame));
        let matrix = interleaved([&first?, &second?], (d.patch * d.patch) as usize);
        Ok(DenseWeights {
            rows: d.hidden,
            columns: PATCH_COLUMNS,
            matrix: Matrix::Floats(self.bf16(&matrix)?),
            bias: self.bf16(&vec![0.0; d.hidden as usize])?,
        })
    }

    /// The projections `prefixes` of the same inputs as one, the outputs of
    /// each after those of the one before.
    fn dense(&self, prefixes: &[&str]) -> Result<DenseWeights> {
        let names: Vec<String> = prefixes.iter().map(|prefix| weight(prefix)).collect();
        let stored = names.iter().map(|name| self.tensor(name));
        let stored = stored.collect::<Result<Vec<_>>>()?;
        let columns = stored[0].dims[0] as u32;
        let rows: Vec<u32> = stored.iter().map(|tensor| tensor.dims[1] as u32).collect();
        let matrix = if is_quantized(stored[0].dtype) {
            let parts = names.iter().zip(&rows);
            let parts: Vec<_> = parts.map(|(name, &r)| RowRange::whole(name, r)).collect();
            let (device, file) = (self.device, self.file);
            Matrix::Planes(TensorLoader { device, file }.plane_parts(&parts, columns)?)
        } else {
            let values = names.iter().map(|name| self.values(name));
            Matrix::Floats(self.bf16(&values.collect::<Result<Vec<_>>>()?.concat())?)
        };
        let offsets = prefixes.iter().zip(&rows).map(|(prefix, &rows)| {
            let name = bias(prefix);
            match self.file.tensor(&name) {
                Some(_) => self.values(&name),
                None => Ok(vec![0.0; rows as usize]),
            }
        });
        Ok(DenseWeights {
            rows: rows.iter().sum(),
            columns,
            matrix,
            bias: self.bf16(&offsets.collect::<Result<Vec<_>>>()?.concat())?,
        })
    }

    /// The values of a float tensor, all exact in bf16.
    fn values(&self, name: &str) -> Result<Vec<f32>> {
        let tensor = self.tensor(name)?;
        let values = dequantize_to_vec(tensor.dtype, tensor.bytes)?;
        if !values.iter().all(|&value| bf16_exact(value)) {
            return Err(ModelError::InexactBf16(name.to_owned()));
        }
        Ok(values)
    }

    fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        let missing = || ModelError::MissingTensor(name.to_owned());
        self.file.tensor(name).ok_or_else(missing)
    }

    fn bf16(&self, values: &[f32]) -> Result<Buffer> {
        let bits: Vec<u16> = values.iter().map(|&value| bf16_bits(value)).collect();
        Ok(self.device.buffer_with(&bits)?)
    }
}

/// Rows of [`PATCH_COLUMNS`]: of each colour, its `pixels` weights in the first
/// frame and then in the second; the rest zeros. A frame has its rows one after
/// another, each colour by colour.
fn interleaved(frames: [&[f32]; 2], pixels: usize) -> Vec<f32> {
    let columns = PATCH_COLUMNS as usize;
    let of_frame = CHANNELS as usize * pixels;
    let mut matrix = vec![0.0; frames[0].len() / of_frame * columns];
    for (frame, weights) in frames.into_iter().enumerate() {
        for (at, colour) in weights.chunks_exact(pixels).enumerate() {
            let (row, channel) = (at / CHANNELS as usize, at % CHANNELS as usize);
            let to = row * columns + (channel * frames.len() + frame) * pixels;
            matrix[to..to + pixels].copy_from_slice(colour);
        }
    }
    matrix
}

#[cfg(test)]
mod tests {
    use splash_gguf::{parse_header, parse_tensor_infos};

    use super::*;
    use crate::reference;
    use crate::test_support::{Stored, header};
    use crate::vision::dimensions::MUSE_GLIMMER;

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
        check_tensors(&index.unwrap(), &MUSE_GLIMMER)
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

    #[test]
    fn a_patch_times_the_joint_matrix_is_the_sum_of_its_frames() {
        const PIXELS: usize = 4;
        const VALUES: usize = 3 * PIXELS;
        let frame = |seed: usize| -> Vec<f32> {
            let value = |at: usize| ((at * 37 + seed) % 101) as f32 / 8.0 - 6.0;
            (0..5 * VALUES).map(value).collect()
        };
        let frames = [frame(3), frame(50)];
        let matrix = interleaved([&frames[0], &frames[1]], PIXELS);
        assert_eq!(matrix.len(), 5 * PATCH_COLUMNS as usize);

        // A still picture: the same pixels in both frames, colour by colour.
        let patch: Vec<f32> = (0..VALUES).map(|at| at as f32 - 5.0).collect();
        let mut row: Vec<f32> = patch.chunks(PIXELS).flat_map(|c| [c, c].concat()).collect();
        row.resize(PATCH_COLUMNS as usize, 7.0);
        let joint = reference::project(&row, &matrix, row.len());
        let [one, other] = frames.map(|frame| reference::project(&patch, &frame, VALUES));
        for (joint, (one, other)) in joint.iter().zip(one.iter().zip(&other)) {
            assert_eq!(joint.0, one.0 + other.0);
        }
    }
}
