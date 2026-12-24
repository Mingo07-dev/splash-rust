//! Rounding of bf16 weights to 4-bit affine groups, the precision drafts run at.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/model/GgufPreparation.cpp, `quantizeGroup` (Apache-2.0; see NOTICE).
//! Changes: a function of whole tensors, split over threads.

use std::num::NonZero;
use std::thread;

use crate::float::{bf16_bits, bf16_to_f32};
use crate::{ModelError, Result};

/// Weights that share a scale and a bias.
pub const AFFINE_GROUP: usize = 64;
/// Bytes of a stored group: scale and bias in bf16, then the codes, two a byte,
/// the first in the low bits.
pub const AFFINE_BLOCK: usize = 2 + 2 + AFFINE_GROUP / 2;
const LAST_CODE: f32 = 15.0;
const LEAST_SCALE: f32 = 1e-7;

type Group = [f32; AFFINE_GROUP];

/// Rounds bf16 weights, whole groups of them, to stored groups.
pub fn quantize_affine4(weights: &[u8]) -> Result<Vec<u8>> {
    let (groups, rest) = weights.as_chunks::<{ 2 * AFFINE_GROUP }>();
    if !rest.is_empty() {
        return Err(ModelError::Unsupported(
            "weights that do not fill affine groups".to_owned(),
        ));
    }
    let mut blocks = vec![0; groups.len() * AFFINE_BLOCK];
    let threads = thread::available_parallelism().map_or(1, NonZero::get);
    let share = groups.len().div_ceil(threads).max(1);
    let finite = thread::scope(|scope| {
        let parts = groups.chunks(share);
        let workers: Vec<_> = parts
            .zip(blocks.chunks_mut(share * AFFINE_BLOCK))
            .map(|(groups, blocks)| {
                scope.spawn(|| {
                    let mut stored = blocks.as_chunks_mut().0.iter_mut();
                    groups.iter().all(|group| {
                        let block = quantize_group(&widened(group));
                        stored.next().zip(block).is_some_and(|(to, block)| {
                            *to = block;
                            true
                        })
                    })
                })
            })
            .collect();
        workers
            .into_iter()
            .all(|worker| worker.join().expect("rounding does not panic"))
    });
    if finite {
        Ok(blocks)
    } else {
        Err(ModelError::Unsupported(
            "projection weights that are not finite".to_owned(),
        ))
    }
}

/// The weights of stored groups.
pub fn dequantize_affine4(blocks: &[u8]) -> Vec<f32> {
    let blocks = blocks.as_chunks::<AFFINE_BLOCK>().0.iter();
    blocks
        .flat_map(|block| {
            let half = |at: usize| bf16_to_f32(u16::from_le_bytes([block[at], block[at + 1]]));
            let (scale, bias) = (half(0), half(2));
            let codes = block[4..].iter().flat_map(|&byte| [byte & 15, byte >> 4]);
            codes.map(move |code| scale * f32::from(code) + bias)
        })
        .collect()
}

fn widened(group: &[u8; 2 * AFFINE_GROUP]) -> Group {
    let bits = group.as_chunks().0;
    std::array::from_fn(|i| bf16_to_f32(u16::from_le_bytes(bits[i])))
}

/// The stored group nearest `weights`, or `None` if one is not finite. The end
/// of their range (which holds 0 above) farther from zero is the bias; the scale
/// is such that 0 is a step of it.
fn quantize_group(weights: &Group) -> Option<[u8; AFFINE_BLOCK]> {
    if !weights.iter().all(|w| w.is_finite()) {
        return None;
    }
    let least = weights.iter().copied().fold(f32::INFINITY, f32::min);
    let most = weights.iter().copied().fold(0.0, f32::max);
    let range = ((most - least) / LAST_CODE).max(LEAST_SCALE);
    let (edge, step) = if least.abs() > most.abs() {
        (least, range)
    } else {
        (most, -range)
    };
    let steps_to_zero = (edge / step).round();
    let (scale, bias) = if steps_to_zero == 0.0 {
        (step, 0.0)
    } else {
        (edge / steps_to_zero, edge)
    };
    let code = |weight: f32| ((weight - bias) / scale).round().clamp(0.0, LAST_CODE) as u8;
    let mut block = [0; AFFINE_BLOCK];
    block[..2].copy_from_slice(&bf16_bits(scale).to_le_bytes());
    block[2..4].copy_from_slice(&bf16_bits(bias).to_le_bytes());
    for (byte, pair) in block[4..].iter_mut().zip(weights.as_chunks::<2>().0) {
        *byte = code(pair[0]) | code(pair[1]) << 4;
    }
    Some(block)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stored(weights: &[f32]) -> Vec<u8> {
        let bits = weights.iter().flat_map(|&w| bf16_bits(w).to_le_bytes());
        quantize_affine4(&bits.collect::<Vec<_>>()).unwrap()
    }

    fn header(block: &[u8]) -> [f32; 2] {
        [0, 2].map(|at| bf16_to_f32(u16::from_le_bytes([block[at], block[at + 1]])))
    }

    #[test]
    fn a_range_of_fifteen_steps_is_stored_exactly() {
        let weights: Vec<f32> = (0..64).map(|i| (i % 16) as f32 * 0.5 - 5.0).collect();
        let blocks = stored(&weights);
        // The minimum is farther from zero: codes count up from it.
        assert_eq!(header(&blocks), [0.5, -5.0]);
        assert_eq!(blocks[4..6], [0x10, 0x32]);
        assert_eq!(dequantize_affine4(&blocks), weights);
    }

    #[test]
    fn codes_count_down_from_a_maximum_farther_from_zero() {
        let weights: Vec<f32> = (0..64).map(|i| 5.0 - (i % 16) as f32 * 0.5).collect();
        let blocks = stored(&weights);
        assert_eq!(header(&blocks), [-0.5, 5.0]);
        assert_eq!(dequantize_affine4(&blocks), weights);
    }

    #[test]
    fn zero_stays_zero_in_a_range_that_does_not_divide() {
        let mut weights = [0.0f32; 64];
        (weights[0], weights[1]) = (-1.0, 0.37);
        let values = dequantize_affine4(&stored(&weights));
        assert_eq!(values[0], -1.0);
        // The scale is rounded after the codes, so zero moves by its rounding.
        assert!(values[2..].iter().all(|v| v.abs() < 0.01), "{values:?}");
        assert!((values[1] - 0.37).abs() < 0.05);
    }

    #[test]
    fn weights_above_zero_keep_zero_in_their_range() {
        let blocks = stored(&[3.0; 64]);
        assert_eq!(header(&blocks)[1], 3.0);
        assert!(dequantize_affine4(&blocks).iter().all(|&v| v == 3.0));
        assert!(
            dequantize_affine4(&stored(&[0.0; 64]))
                .iter()
                .all(|&v| v == 0.0)
        );
    }

    #[test]
    fn groups_keep_their_order_over_the_threads() {
        let weights: Vec<f32> = (0..64 * 1000).map(|i| (i / 64) as f32).collect();
        let values = dequantize_affine4(&stored(&weights));
        let steps = values.iter().zip(&weights);
        assert!(steps.clone().all(|(v, w)| (v - w).abs() <= w / 128.0));
    }

    #[test]
    fn weights_that_are_not_finite_and_partial_groups_are_refused() {
        let mut bits = vec![0u8; 128 * 3];
        assert!(quantize_affine4(&bits[..130]).is_err());
        bits[200..202].copy_from_slice(&0x7F80u16.to_le_bytes());
        assert!(quantize_affine4(&bits).is_err());
    }
}
