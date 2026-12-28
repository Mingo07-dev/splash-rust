//! CPU dequantisation of GGUF tensor data to f32.
//!
//! Block layouts follow ggml's `dequantize_row_*` (llama.cpp, MIT).

use crate::error::{GgufError, Result};
use crate::tensor_type::TensorType;

/// Non-linear 4-bit quantisation values, ggml's `kvalues_iq4nl`.
const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Dequantises `bytes` of type `dtype` into `out`, one f32 per element.
///
/// Returns [`GgufError::DequantOutputLength`] when `out` is not exactly the
/// length the blocks of `bytes` dequantise to.
pub fn dequantize(dtype: TensorType, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    let (expected, block_size, type_size) = expected_out_len(dtype, bytes)?;
    if expected != out.len() {
        return Err(GgufError::DequantOutputLength {
            expected,
            actual: out.len(),
        });
    }
    for (block, y) in bytes
        .chunks_exact(type_size)
        .zip(out.chunks_exact_mut(block_size))
    {
        dequant_block(dtype, block, y)?;
    }
    Ok(())
}

/// Same as [`dequantize`], allocating the output.
pub fn dequantize_to_vec(dtype: TensorType, bytes: &[u8]) -> Result<Vec<f32>> {
    let out_len = expected_out_len(dtype, bytes)?.0;
    let mut out = vec![0.0; out_len];
    dequantize(dtype, bytes, &mut out)?;
    Ok(out)
}

/// Converts IEEE 754 binary16 bits to f32 (exact).
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = (u32::from(bits) & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    match exp {
        0 if mant == 0 => f32::from_bits(sign),
        0 => {
            // Subnormal: shift the mantissa left until bit 10 is set,
            // decreasing the exponent for every shift.
            let mut exp = 113i32;
            let mut mant = mant;
            while mant & 0x400 == 0 {
                mant <<= 1;
                exp -= 1;
            }
            f32::from_bits(sign | ((exp as u32) << 23) | ((mant & 0x3FF) << 13))
        }
        31 => f32::from_bits(sign | 0x7F80_0000 | (mant << 13)),
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13)),
    }
}

/// Converts bfloat16 bits to f32 (exact).
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Layout of `bytes` of type `dtype` as `(out_len, block_size, type_size)`.
///
/// `out_len` is the number of f32 elements the blocks dequantise to.
/// Returns [`GgufError::UnsupportedDequant`] when `dtype` has no CPU layout and
/// [`GgufError::DequantLength`] when `bytes` does not hold whole blocks.
fn expected_out_len(dtype: TensorType, bytes: &[u8]) -> Result<(usize, usize, usize)> {
    let (block_size, type_size) =
        block_layout(dtype).ok_or(GgufError::UnsupportedDequant(dtype))?;
    if !bytes.len().is_multiple_of(type_size) {
        return Err(GgufError::DequantLength {
            dtype,
            len: bytes.len(),
        });
    }
    Ok((bytes.len() / type_size * block_size, block_size, type_size))
}

/// `(block_size, type_size)` for the types with a CPU dequantisation.
fn block_layout(dtype: TensorType) -> Option<(usize, usize)> {
    match dtype {
        TensorType::F32
        | TensorType::F16
        | TensorType::BF16
        | TensorType::Q8_0
        | TensorType::Q4_1
        | TensorType::IQ4_NL
        | TensorType::Q4_K
        | TensorType::Q5_K
        | TensorType::Q6_K => Some((dtype.block_size() as usize, dtype.type_size() as usize)),
        _ => None,
    }
}

/// Decodes one block of `dtype`; the caller checked the layout first.
///
/// Returns [`GgufError::UnsupportedDequant`] for a type without a CPU layout.
fn dequant_block(dtype: TensorType, block: &[u8], y: &mut [f32]) -> Result<()> {
    match dtype {
        TensorType::F32 => dequant_f32_block(block, y),
        TensorType::F16 => dequant_f16_block(block, y),
        TensorType::BF16 => dequant_bf16_block(block, y),
        TensorType::Q8_0 => dequant_q8_0_block(block, y),
        TensorType::Q4_1 => dequant_q4_1_block(block, y),
        TensorType::IQ4_NL => dequant_iq4_nl_block(block, y),
        TensorType::Q4_K => dequant_q4_k_block(block, y),
        TensorType::Q5_K => dequant_q5_k_block(block, y),
        TensorType::Q6_K => dequant_q6_k_block(block, y),
        _ => return Err(GgufError::UnsupportedDequant(dtype)),
    }
    Ok(())
}

fn dequant_f32_block(block: &[u8], y: &mut [f32]) {
    y[0] = f32::from_le_bytes([block[0], block[1], block[2], block[3]]);
}

fn dequant_f16_block(block: &[u8], y: &mut [f32]) {
    y[0] = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
}

fn dequant_bf16_block(block: &[u8], y: &mut [f32]) {
    y[0] = bf16_to_f32(u16::from_le_bytes([block[0], block[1]]));
}

fn dequant_q8_0_block(block: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    for (y, &q) in y.iter_mut().zip(&block[2..34]) {
        *y = d * (q as i8 as f32);
    }
}

fn dequant_q4_1_block(block: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let m = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    for (j, &q) in block[4..20].iter().enumerate() {
        y[j] = d * f32::from(q & 0xF) + m;
        y[j + 16] = d * f32::from(q >> 4) + m;
    }
}

fn dequant_iq4_nl_block(block: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    for (j, &q) in block[2..18].iter().enumerate() {
        y[j] = d * (KVALUES_IQ4NL[(q & 0xF) as usize] as f32);
        y[j + 16] = d * (KVALUES_IQ4NL[(q >> 4) as usize] as f32);
    }
}

/// Scale and minimum of K-quant sub-block `j`.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn dequant_q4_k_block(block: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let qs = &block[16..144];
    for c in 0..4 {
        let q = &qs[32 * c..32 * c + 32];
        let (sc1, m1) = scale_min_k4(2 * c, scales);
        let (sc2, m2) = scale_min_k4(2 * c + 1, scales);
        let d1 = d * sc1 as f32;
        let mm1 = dmin * m1 as f32;
        let d2 = d * sc2 as f32;
        let mm2 = dmin * m2 as f32;
        for l in 0..32 {
            y[64 * c + l] = d1 * (q[l] & 0xF) as f32 - mm1;
            y[64 * c + 32 + l] = d2 * (q[l] >> 4) as f32 - mm2;
        }
    }
}

fn dequant_q5_k_block(block: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let qh = &block[16..48];
    let qs = &block[48..176];
    for c in 0..4 {
        let q = &qs[32 * c..32 * c + 32];
        let (sc1, m1) = scale_min_k4(2 * c, scales);
        let (sc2, m2) = scale_min_k4(2 * c + 1, scales);
        let d1 = d * sc1 as f32;
        let mm1 = dmin * m1 as f32;
        let d2 = d * sc2 as f32;
        let mm2 = dmin * m2 as f32;
        let u1 = 1u8 << (2 * c);
        let u2 = 2u8 << (2 * c);
        for l in 0..32 {
            let v1 = (q[l] & 0xF) + u8::from(qh[l] & u1 != 0) * 16;
            let v2 = (q[l] >> 4) + u8::from(qh[l] & u2 != 0) * 16;
            y[64 * c + l] = d1 * v1 as f32 - mm1;
            y[64 * c + 32 + l] = d2 * v2 as f32 - mm2;
        }
    }
}

fn dequant_q6_k_block(block: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    for h in 0..2 {
        let ql = &ql[64 * h..];
        let qh = &qh[32 * h..];
        let sc = &scales[8 * h..];
        let base = 128 * h;
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
            let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
            y[base + l] = d * sc[is] as i8 as f32 * q1 as f32;
            y[base + l + 32] = d * sc[is + 2] as i8 as f32 * q2 as f32;
            y[base + l + 64] = d * sc[is + 4] as i8 as f32 * q3 as f32;
            y[base + l + 96] = d * sc[is + 6] as i8 as f32 * q4 as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Asserts `bytes` holds exactly `n_blocks` blocks of `dtype`.
    fn assert_blocks(dtype: TensorType, bytes: &[u8], n_blocks: u64) {
        assert_eq!(bytes.len() as u64, n_blocks * dtype.type_size());
    }

    #[test]
    fn f16_to_f32_is_exact() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
        assert_eq!(f16_to_f32(0x0001), 5.960_464_5e-8);
        assert_eq!(
            f16_to_f32(0x0001).to_bits(),
            f32::from_bits(0x3380_0000).to_bits()
        );
        assert_eq!(
            f16_to_f32(0x03FF).to_bits(),
            f32::from_bits(0x387F_C000).to_bits()
        );
        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn bf16_to_f32_is_exact() {
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0xC040), -3.0);
    }

    #[test]
    fn f32_and_f16_round_trip() {
        let values = [1.5f32, -2.0];
        let mut bytes = Vec::new();
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        assert_blocks(TensorType::F32, &bytes, 2);
        let mut out = [0.0f32; 2];
        dequantize(TensorType::F32, &bytes, &mut out).unwrap();
        assert_eq!(out, values);

        let mut bytes = Vec::new();
        for bits in [0x3C00u16, 0xC000] {
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        assert_blocks(TensorType::F16, &bytes, 2);
        let mut out = [0.0f32; 2];
        dequantize(TensorType::F16, &bytes, &mut out).unwrap();
        assert_eq!(out, [1.0, -2.0]);
    }

    #[test]
    fn q8_0_matches_ggml() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
        for i in 0..32i8 {
            bytes.push((i - 16) as u8);
        }
        assert_blocks(TensorType::Q8_0, &bytes, 1);
        let out = dequantize_to_vec(TensorType::Q8_0, &bytes).unwrap();
        assert_eq!(out.len(), 32);
        for (i, y) in out.iter().enumerate() {
            assert_eq!(*y, 0.5 * (i as f32 - 16.0), "element {i}");
        }
    }

    #[test]
    fn iq4_nl_matches_ggml() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        for j in 0..16u8 {
            bytes.push(j | ((15 - j) << 4));
        }
        assert_blocks(TensorType::IQ4_NL, &bytes, 1);
        let out = dequantize_to_vec(TensorType::IQ4_NL, &bytes).unwrap();
        assert_eq!(out.len(), 32);
        for j in 0..16 {
            assert_eq!(out[j], KVALUES_IQ4NL[j] as f32, "low half {j}");
            assert_eq!(out[j + 16], KVALUES_IQ4NL[15 - j] as f32, "high half {j}");
        }
    }

    #[test]
    fn q4_1_matches_ggml() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
        bytes.extend_from_slice(&0xC000u16.to_le_bytes()); // m = -2.0
        for j in 0..16u8 {
            bytes.push(j | ((15 - j) << 4));
        }
        assert_blocks(TensorType::Q4_1, &bytes, 1);
        let out = dequantize_to_vec(TensorType::Q4_1, &bytes).unwrap();
        assert_eq!(out.len(), 32);
        for j in 0..16 {
            assert_eq!(out[j], 0.5 * j as f32 - 2.0, "low half {j}");
            assert_eq!(out[j + 16], 0.5 * (15 - j) as f32 - 2.0, "high half {j}");
        }
    }

    #[test]
    fn q4_k_matches_ggml() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        bytes.extend_from_slice(&0x3800u16.to_le_bytes()); // dmin = 0.5
        bytes.extend_from_slice(&[0x01; 12]);
        bytes.extend_from_slice(&[0x21; 128]);
        assert_blocks(TensorType::Q4_K, &bytes, 1);
        let out = dequantize_to_vec(TensorType::Q4_K, &bytes).unwrap();
        assert_eq!(out.len(), 256);
        let expected = [0.5, 1.5, 0.5, 1.5, 1.0, 2.0, 1.0, 2.0];
        for (k, &e) in expected.iter().enumerate() {
            for l in 0..32 {
                assert_eq!(out[32 * k + l], e, "sub-block {k}, element {l}");
            }
        }
    }

    #[test]
    fn q5_k_matches_ggml() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        bytes.extend_from_slice(&0x0000u16.to_le_bytes()); // dmin = 0.0
        bytes.extend_from_slice(&[0x01; 12]);
        bytes.extend_from_slice(&[0x05; 32]); // qh
        bytes.extend_from_slice(&[0x00; 128]); // qs
        assert_blocks(TensorType::Q5_K, &bytes, 1);
        let out = dequantize_to_vec(TensorType::Q5_K, &bytes).unwrap();
        assert_eq!(out.len(), 256);
        let expected = [16.0, 0.0, 16.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        for (k, &e) in expected.iter().enumerate() {
            for l in 0..32 {
                assert_eq!(out[32 * k + l], e, "sub-block {k}, element {l}");
            }
        }
    }

    #[test]
    fn q5_k_high_bits_shared() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        bytes.extend_from_slice(&0x0000u16.to_le_bytes()); // dmin = 0.0
        bytes.extend_from_slice(&[0x01; 12]); // scales
        bytes.extend_from_slice(&[0xFF; 32]); // qh, every high bit set
        bytes.extend_from_slice(&[0x00; 128]); // qs
        assert_blocks(TensorType::Q5_K, &bytes, 1);
        let out = dequantize_to_vec(TensorType::Q5_K, &bytes).unwrap();
        assert_eq!(out.len(), 256);
        for (i, y) in out.iter().enumerate() {
            assert_eq!(*y, 16.0, "element {i}");
        }
    }

    #[test]
    fn q6_k_matches_ggml() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&[0x00; 128]); // ql
        bytes.extend_from_slice(&[0x00; 64]); // qh
        for i in 0..16i8 {
            bytes.push(i as u8);
        }
        bytes.extend_from_slice(&0x3C00u16.to_le_bytes()); // d, at the end
        assert_blocks(TensorType::Q6_K, &bytes, 1);
        let out = dequantize_to_vec(TensorType::Q6_K, &bytes).unwrap();
        assert_eq!(out.len(), 256);
        for h in 0..2 {
            for g in 0..4 {
                for l in 0..32 {
                    let expected = -32.0 * (8 * h + l / 16 + 2 * g) as f32;
                    assert_eq!(
                        out[128 * h + 32 * g + l],
                        expected,
                        "half {h}, group {g}, element {l}"
                    );
                }
            }
        }
    }

    #[test]
    fn q6_k_negative_scale() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&[0x00; 128]); // ql
        bytes.extend_from_slice(&[0x00; 64]); // qh
        bytes.extend_from_slice(&[0xFF; 16]); // scales, all i8 -1
        bytes.extend_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0, at the end
        assert_blocks(TensorType::Q6_K, &bytes, 1);
        let out = dequantize_to_vec(TensorType::Q6_K, &bytes).unwrap();
        assert_eq!(out.len(), 256);
        for (i, y) in out.iter().enumerate() {
            assert_eq!(*y, 32.0, "element {i}");
        }
    }

    #[test]
    fn error_cases() {
        assert_eq!(
            dequantize_to_vec(TensorType::Q4_0, &[0u8; 18]),
            Err(GgufError::UnsupportedDequant(TensorType::Q4_0))
        );
        assert_eq!(
            dequantize_to_vec(TensorType::Q8_0, &[0u8; 33]),
            Err(GgufError::DequantLength {
                dtype: TensorType::Q8_0,
                len: 33
            })
        );
        let mut out = [0.0f32; 31];
        assert_eq!(
            dequantize(TensorType::Q8_0, &[0u8; 34], &mut out),
            Err(GgufError::DequantOutputLength {
                expected: 32,
                actual: 31
            })
        );
        assert_eq!(dequantize_to_vec(TensorType::Q8_0, &[]), Ok(Vec::new()));
    }
}
