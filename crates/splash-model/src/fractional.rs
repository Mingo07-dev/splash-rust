//! Weights in Meta's packed INT4 (`fractional_q4`) as GGUF's Q4_K holds them.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/model/GgufPreparation.cpp, `fractionalBlock` (Apache-2.0; see
//! NOTICE). Changes: a function of whole tensors, split over threads.

use crate::blocks::fill_blocks;
use crate::float::{f16_bits, f16_to_f32};
use crate::{ModelError, Result};

/// Weights that share a scale and a zero point, those of a Q4_K block.
pub const FRACTIONAL_GROUP: usize = 256;
/// Bytes of a group's codes, two a byte, the first in the low bits.
const CODE_BYTES: usize = FRACTIONAL_GROUP / 2;
/// A Q4_K block: a scale and a minimum in f16, six bits of each for every 32
/// weights, then the codes.
const BLOCK_BYTES: usize = 2 + 2 + 12 + CODE_BYTES;

/// Weights `(code + offset) * scale`, by group.
#[derive(Clone, Copy, Debug)]
pub struct FractionalWeights<'a> {
    pub codes: &'a [u8],
    /// f16, little-endian, as the offsets.
    pub scales: &'a [u8],
    pub offsets: &'a [u8],
}

/// The Q4_K blocks of `weights`: the codes and scales as they are, and
/// `offset * scale` as near as a block can hold it, half an f16's step at most.
pub fn q4_k_blocks(weights: FractionalWeights<'_>) -> Result<Vec<u8>> {
    let (codes, rest) = weights.codes.as_chunks::<CODE_BYTES>();
    let halves = |bytes: &'_ [u8]| bytes.len() == 2 * codes.len();
    if !rest.is_empty() || !halves(weights.scales) || !halves(weights.offsets) {
        return Err(ModelError::Unsupported(
            "packed weights without a scale and an offset for each group".to_owned(),
        ));
    }
    let [scales, offsets] = [weights.scales, weights.offsets].map(|bytes| bytes.as_chunks().0);
    let block = |group: usize| {
        let half = |values: &[[u8; 2]]| u16::from_le_bytes(values[group]);
        q4_k_block(&codes[group], half(scales), half(offsets))
    };
    fill_blocks(codes.len(), block).ok_or_else(|| {
        ModelError::Unsupported("packed weights whose scale or offset Q4_K cannot hold".to_owned())
    })
}

/// The block of one group, or `None` if a block cannot hold its scale or its
/// minimum.
fn q4_k_block(codes: &[u8; CODE_BYTES], scale: u16, offset: u16) -> Option<[u8; BLOCK_BYTES]> {
    let step = f64::from(f16_to_f32(scale));
    let (unit, count) = minimum(-(step * f64::from(f16_to_f32(offset))))?;
    if !step.is_finite() {
        return None;
    }
    let mut block = [0; BLOCK_BYTES];
    block[..2].copy_from_slice(&scale.to_le_bytes());
    block[2..4].copy_from_slice(&unit.to_le_bytes());
    // Each 32 weights are by one scale and `count` minima, whose six bits are
    // spread over three bytes.
    block[4..8].fill(1);
    block[8..12].fill(count | (count >> 4) << 6);
    block[12..16].fill(1 | (count & 15) << 4);
    // A block's byte has two codes 32 apart, where the group's has neighbours.
    let (pairs, codes) = (
        block[16..].as_chunks_mut::<32>().0,
        codes.as_chunks::<32>().0,
    );
    for (pairs, codes) in pairs.iter_mut().zip(codes) {
        let (low, high) = codes.split_at(16);
        for (pair, (low, high)) in pairs.as_chunks_mut().0.iter_mut().zip(low.iter().zip(high)) {
            *pair = [low & 15 | high << 4, low >> 4 | high & 0xf0];
        }
    }
    Some(block)
}

/// The f16 and how often to take it, 63 times at most, that are nearest to
/// `value`: the fewest times of those as near.
fn minimum(value: f64) -> Option<(u16, u8)> {
    // An even count is no nearer than its half, unless that one's unit is
    // beyond the largest f16.
    let step = if value.abs() <= 65504.0 { 2 } else { 1 };
    let products = (1..64).step_by(step).map(|count| {
        let unit = f16_bits(value / f64::from(count));
        let error = (f64::from(f16_to_f32(unit)) * f64::from(count) - value).abs();
        (error, unit, count)
    });
    let (error, unit, count) = products.min_by(|a, b| a.0.total_cmp(&b.0))?;
    error.is_finite().then_some((unit, count))
}

#[cfg(test)]
mod tests {
    use splash_gguf::{TensorType, dequantize_to_vec};

    use super::*;

    /// The weights of the groups' blocks.
    fn dequantized(codes: &[u8], scales: &[f64], offsets: &[f64]) -> Result<Vec<f32>> {
        let halves = |values: &[f64]| -> Vec<u8> {
            let bits = values.iter().flat_map(|&v| f16_bits(v).to_le_bytes());
            bits.collect()
        };
        let blocks = q4_k_blocks(FractionalWeights {
            codes,
            scales: &halves(scales),
            offsets: &halves(offsets),
        })?;
        Ok(dequantize_to_vec(TensorType::Q4_K, &blocks).unwrap())
    }

    #[test]
    fn weights_keep_their_places() {
        // Codes that differ from those near them, and between two groups.
        let code = |i: usize| (i * 7 + i / 16 + i / 256) as u8 & 15;
        let codes: Vec<u8> = (0..256)
            .map(|byte| code(2 * byte) | code(2 * byte + 1) << 4)
            .collect();
        let got = dequantized(&codes, &[0.5, 2.0], &[-7.5, 0.25]).unwrap();
        let want: Vec<f32> = (0..512)
            .map(|i| {
                let (scale, offset) = [(0.5, -7.5), (2.0, 0.25)][i / 256];
                (f32::from(code(i)) + offset) * scale
            })
            .collect();
        assert_eq!(got, want);
    }

    #[test]
    fn an_offset_is_held_nearer_than_by_one_f16() {
        let (scale, offset) = (0.0123, -7.123);
        let [scale, offset] = [scale, offset].map(|v| f64::from(f16_to_f32(f16_bits(v))));
        let got = dequantized(&[0; 128], &[scale], &[offset]).unwrap();
        let want = scale * offset;
        let error = (f64::from(got[0]) - want).abs();
        let alone = f64::from(f16_to_f32(f16_bits(want)));
        assert!(error < (alone - want).abs() / 8.0, "{error}");
    }

    #[test]
    fn a_minimum_is_as_few_units_as_hold_it() {
        assert_eq!(minimum(3.0), Some((f16_bits(3.0), 1)));
        assert_eq!(minimum(-0.0), Some((0x8000, 1)));
        // Over the largest f16: 2 units of half of it.
        assert_eq!(minimum(131_008.0), Some((f16_bits(65504.0), 2)));
        assert_eq!(minimum(1e7), None);
        assert_eq!(minimum(f64::NAN), None);
    }

    #[test]
    fn weights_a_block_cannot_hold_are_refused() {
        let codes = [0; 128];
        assert!(dequantized(&codes, &[1.0], &[1.0]).is_ok());
        for (scale, offset) in [(1e9, 1.0), (1.0, 1e9), (0.0, 1e9), (60_000.0, 1000.0)] {
            let refused = dequantized(&codes, &[scale], &[offset]).is_err();
            assert!(refused, "{scale} {offset}");
        }
    }

    #[test]
    fn groups_without_their_scale_or_offset_are_refused() {
        for (codes, scales, offsets) in [(127, 1, 1), (128, 0, 1), (128, 1, 2), (0, 1, 1)] {
            let read = dequantized(&vec![0; codes], &vec![1.0; scales], &vec![1.0; offsets]);
            assert!(read.is_err(), "{codes} {scales} {offsets}");
        }
        assert!(dequantized(&[], &[], &[]).unwrap().is_empty());
    }
}
