//! Weights in NVFP4 as NVIDIA's Model Optimizer stores them, in the blocks the
//! kernels repack.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/model/GgufPreparation.cpp and runtime/metal/abi/QuantFormat.h
//! (Apache-2.0; see NOTICE). Changes: a function of whole rows, split over
//! threads.

use crate::blocks::fill_blocks;
use crate::planes::RowRange;
use crate::safetensors::{Dtype, Safetensors};
use crate::{ModelError, Result};

/// Weights of a block.
pub const NVFP4_BLOCK: usize = 256;
/// Weights that share a scale.
pub const NVFP4_GROUP: usize = 16;
const SCALES: usize = NVFP4_BLOCK / NVFP4_GROUP;
const CODE_BYTES: usize = NVFP4_BLOCK / 2;
/// A block's scales, the tensor's scale, the codes.
const BLOCK_BYTES: usize = SCALES + 4 + CODE_BYTES;

/// Weights `code * scale * tensor_scale`.
#[derive(Clone, Copy, Debug)]
pub struct Nvfp4Weights<'a> {
    /// E2M1, two a byte, the first in the low bits.
    pub codes: &'a [u8],
    /// E4M3, one for each [`NVFP4_GROUP`] weights.
    pub scales: &'a [u8],
    pub tensor_scale: f32,
}

/// The blocks of `weights`, every bit of them as stored.
pub fn nvfp4_blocks(weights: Nvfp4Weights<'_>) -> Result<Vec<u8>> {
    let (codes, codes_left) = weights.codes.as_chunks::<CODE_BYTES>();
    let (scales, scales_left) = weights.scales.as_chunks::<SCALES>();
    if codes.len() != scales.len() || !codes_left.is_empty() || !scales_left.is_empty() {
        return Err(ModelError::Unsupported(
            "NVFP4 weights that do not fill blocks of 256".to_owned(),
        ));
    }
    let block = |index: usize| {
        // All exponent and mantissa bits set are the format's NaN.
        let numbers = scales[index].iter().all(|scale| scale & 0x7f != 0x7f);
        let mut block = [0; BLOCK_BYTES];
        block[..SCALES].copy_from_slice(&scales[index]);
        block[SCALES..SCALES + 4].copy_from_slice(&weights.tensor_scale.to_le_bytes());
        block[SCALES + 4..].copy_from_slice(&codes[index]);
        numbers.then_some(block)
    };
    fill_blocks(codes.len(), block)
        .filter(|_| weights.tensor_scale.is_finite())
        .ok_or_else(|| ModelError::Unsupported("NVFP4 scales that are not finite".to_owned()))
}

/// The weights of a module of `rows` x `columns`, as Model Optimizer names their
/// parts.
pub(crate) fn module<'a>(
    files: &'a Safetensors,
    name: &str,
    [rows, columns]: [u32; 2],
) -> Result<Nvfp4Weights<'a>> {
    let groups = columns / NVFP4_GROUP as u32;
    Ok(Nvfp4Weights {
        codes: files.bytes(&format!("{name}.weight"), &[rows, columns / 2], Dtype::U8)?,
        scales: files.bytes(
            &format!("{name}.weight_scale"),
            &[rows, groups],
            Dtype::F8E4M3,
        )?,
        tensor_scale: files.number(&format!("{name}.weight_scale_2"))?,
    })
}

/// The blocks of the rows `run` of a module.
pub(crate) fn module_blocks(
    files: &Safetensors,
    run: &RowRange<'_>,
    columns: u32,
) -> Result<Vec<u8>> {
    let whole = module(files, run.tensor, [run.tensor_rows, columns])?;
    nvfp4_blocks(Nvfp4Weights {
        codes: run.of(whole.codes),
        scales: run.of(whole.scales),
        tensor_scale: whole.tensor_scale,
    })
}

/// The weights of [`nvfp4_blocks`].
pub fn dequantize_nvfp4(blocks: &[u8]) -> Vec<f32> {
    let blocks = blocks.as_chunks::<BLOCK_BYTES>().0.iter();
    blocks
        .flat_map(|block| {
            let (scales, rest) = block.split_at(SCALES);
            let (tensor_scale, codes) = rest.split_first_chunk().expect("a block has a scale");
            let tensor_scale = f32::from_le_bytes(*tensor_scale);
            let codes = codes.iter().flat_map(|&byte| [byte & 15, byte >> 4]);
            codes.enumerate().map(move |(at, code)| {
                // Exact but for the last product.
                e2m1(code) * e4m3(scales[at / NVFP4_GROUP]) * tensor_scale
            })
        })
        .collect()
}

fn e2m1(code: u8) -> f32 {
    const MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let magnitude = MAGNITUDES[usize::from(code & 7)];
    if code & 8 == 0 { magnitude } else { -magnitude }
}

fn e4m3(bits: u8) -> f32 {
    let (exponent, mantissa) = (i32::from(bits >> 3 & 15), f32::from(bits & 7));
    let magnitude = match exponent {
        0 => mantissa / 8.0 * 2f32.powi(-6),
        _ => (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7),
    };
    if bits & 0x80 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_keep_their_places_and_take_their_groups_scale() {
        let code = |i: usize| (i * 7 + i / 16) as u8 & 15;
        let codes: Vec<u8> = (0..256)
            .map(|byte| code(2 * byte) | code(2 * byte + 1) << 4)
            .collect();
        // 2^-9, 1, 1.125, 448: the least, two of the middle and the most.
        let scales: Vec<u8> = (0..32).map(|i| [0x01, 0x38, 0x39, 0x7e][i % 4]).collect();
        let blocks = nvfp4_blocks(Nvfp4Weights {
            codes: &codes,
            scales: &scales,
            tensor_scale: 0.25,
        });
        let blocks = blocks.unwrap();
        assert_eq!(blocks.len(), 2 * 148);
        let values = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let want: Vec<f32> = (0..512)
            .map(|i| {
                let scale = [1.0 / 512.0, 1.0, 1.125, 448.0][i / 16 % 4] * 0.25;
                let value = values[usize::from(code(i) & 7)] * scale;
                if code(i) < 8 { value } else { -value }
            })
            .collect();
        assert_eq!(dequantize_nvfp4(&blocks), want);
    }

    #[test]
    fn weights_that_are_no_blocks_or_numbers_are_refused() {
        let blocks = |codes, scales: &[u8], tensor_scale| {
            nvfp4_blocks(Nvfp4Weights {
                codes: &vec![0; codes],
                scales,
                tensor_scale,
            })
        };
        assert!(blocks(128, &[0x7e; 16], 1.0).is_ok());
        assert!(blocks(127, &[0; 16], 1.0).is_err());
        assert!(blocks(128, &[0; 15], 1.0).is_err());
        assert!(blocks(256, &[0; 16], 1.0).is_err());
        assert!(blocks(128, &[0x7f; 16], 1.0).is_err());
        assert!(blocks(128, &[0; 16], f32::INFINITY).is_err());
    }
}
