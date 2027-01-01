//! The weights of a tower's operations in GPU buffers.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/model/MuseGlimmerVision.cpp and VisionPreparation.cpp (Apache-2.0;
//! see NOTICE). Changes: read from the projector's GGUF alone, each tensor
//! into a buffer of its own instead of an image prepared on the disk.

use std::collections::HashSet;

use splash_gguf::{GgufFile, TensorIndex, TensorInfo, TensorType, TensorView, dequantize_to_vec};
use splash_metal::{Buffer, Device};

use super::CHANNELS;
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

/// How a tensor is stored, and whether it may be missing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Role {
    /// Floats.
    Values,
    /// Floats, or no tensor for zeros.
    Bias,
    /// Floats or quantized rows.
    Matrix,
}

/// A tensor of a tower: its name, its dimensions as the file has them, the
/// columns first, and its role.
pub(super) type Wanted = (String, Vec<u32>, Role);

/// The still frames of a patch, whose weights are a tensor each.
pub(super) const FRAMES: [&str; 2] = ["v.patch_embd.weight", "v.patch_embd.weight.1"];

/// What a patch's projection is named by.
pub(super) const PATCH: &str = "v.patch_embd";

pub(super) fn weight(prefix: &str) -> String {
    format!("{prefix}.weight")
}

pub(super) fn bias(prefix: &str) -> String {
    format!("{prefix}.bias")
}

/// Refuses a file that lacks a tensor of the tower, has one of another shape
/// or type, or has any more.
pub(super) fn check_tensors(index: &TensorIndex, wanted: &[Wanted]) -> Result<()> {
    for (name, dims, role) in wanted {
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
pub(super) struct Loader<'a> {
    pub device: &'a Device,
    pub file: &'a GgufFile,
}

impl Loader<'_> {
    pub fn norm(&self, prefix: &str) -> Result<LayerNormWeights> {
        Ok(LayerNormWeights {
            weight: self.bf16(&self.values(&weight(prefix))?)?,
            bias: self.bf16(&self.values(&bias(prefix))?)?,
        })
    }

    /// The projection of a patch of `side` pixels to `rows` values, from
    /// `columns` of a stored row: the tensors of its `frames` as one matrix.
    pub fn patch(
        &self,
        frames: &[&str],
        side: u32,
        [rows, columns]: [u32; 2],
    ) -> Result<DenseWeights> {
        let frames = frames.iter().map(|frame| self.values(frame));
        let frames = frames.collect::<Result<Vec<_>>>()?;
        let pixels = (side * side) as usize;
        let matrix = interleaved(&frames, pixels, columns as usize);
        Ok(DenseWeights {
            rows,
            columns,
            matrix: Matrix::Floats(self.bf16(&matrix)?),
            bias: self.bf16(&self.bias_or_zeros(PATCH, rows)?)?,
        })
    }

    /// The projections `prefixes` of the same inputs as one, the outputs of
    /// each after those of the one before.
    pub fn dense(&self, prefixes: &[&str]) -> Result<DenseWeights> {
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
        let offsets = prefixes.iter().zip(&rows);
        let offsets = offsets.map(|(prefix, &rows)| self.bias_or_zeros(prefix, rows));
        Ok(DenseWeights {
            rows: rows.iter().sum(),
            columns,
            matrix,
            bias: self.bf16(&offsets.collect::<Result<Vec<_>>>()?.concat())?,
        })
    }

    fn bias_or_zeros(&self, prefix: &str, rows: u32) -> Result<Vec<f32>> {
        let name = bias(prefix);
        match self.file.tensor(&name) {
            Some(_) => self.values(&name),
            None => Ok(vec![0.0; rows as usize]),
        }
    }

    /// The values of a float tensor, all exact in bf16.
    pub fn values(&self, name: &str) -> Result<Vec<f32>> {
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

    pub fn bf16(&self, values: &[f32]) -> Result<Buffer> {
        let bits: Vec<u16> = values.iter().map(|&value| bf16_bits(value)).collect();
        Ok(self.device.buffer_with(&bits)?)
    }
}

/// Rows of `columns`: of each colour, its `pixels` weights in one frame after
/// the other; the rest zeros. A frame has its rows one after
/// another, each colour by colour.
fn interleaved(frames: &[Vec<f32>], pixels: usize, columns: usize) -> Vec<f32> {
    let of_frame = CHANNELS as usize * pixels;
    let mut matrix = vec![0.0; frames[0].len() / of_frame * columns];
    for (frame, weights) in frames.iter().enumerate() {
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
    use super::*;
    use crate::reference;

    #[test]
    fn a_patch_times_the_joint_matrix_is_the_sum_of_its_frames() {
        const PIXELS: usize = 4;
        const VALUES: usize = 3 * PIXELS;
        const COLUMNS: usize = 32;
        let frame = |seed: usize| -> Vec<f32> {
            let value = |at: usize| ((at * 37 + seed) % 101) as f32 / 8.0 - 6.0;
            (0..5 * VALUES).map(value).collect()
        };
        let frames = [frame(3), frame(50)];
        let matrix = interleaved(&frames, PIXELS, COLUMNS);
        assert_eq!(matrix.len(), 5 * COLUMNS);

        // A still picture: the same pixels in both frames, colour by colour.
        let patch: Vec<f32> = (0..VALUES).map(|at| at as f32 - 5.0).collect();
        let mut row: Vec<f32> = patch.chunks(PIXELS).flat_map(|c| [c, c].concat()).collect();
        row.resize(COLUMNS, 7.0);
        let joint = reference::project(&row, &matrix, row.len());
        let [one, other] = frames.map(|frame| reference::project(&patch, &frame, VALUES));
        for (joint, (one, other)) in joint.iter().zip(one.iter().zip(&other)) {
            assert_eq!(joint.0, one.0 + other.0);
        }
    }
}
