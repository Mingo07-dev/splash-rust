//! libjpeg-turbo's `islow` inverse DCT in 13-bit fixed point, with the word
//! sizes of its Arm kernel (`jidctint-neon.c`; see THIRD_PARTY_NOTICES.md):
//! columns first, then rows. The sizes show only where a corrupt file takes
//! values out of range, which upstream decodes too.

use super::scan::Block;

/// The fraction bits of the constants.
const BITS: u32 = 13;
/// The fraction bits kept between the two passes.
const KEPT: u32 = 2;

/// One pass over eight 16-bit values, before its results are scaled down:
/// sums of inputs wrap at 16 bits, everything else at 32.
fn pass(v: [i16; 8]) -> [i32; 8] {
    let [v0, v1, v2, v3, v4, v5, v6, v7] = v.map(i32::from);
    let t2 = v2 * 4433 + v6 * (4433 - 15137);
    let t3 = v2 * (4433 + 6270) + v6 * 4433;
    let short = |sum: i32| i32::from(sum as i16);
    let t0 = short(v0 + v4) << BITS;
    let t1 = short(v0 - v4) << BITS;
    let even = [
        t0.wrapping_add(t3),
        t1.wrapping_add(t2),
        t1.wrapping_sub(t2),
        t0.wrapping_sub(t3),
    ];

    let z3 = short(v7 + v3);
    let z4 = short(v5 + v1);
    let w3 = z3 * (9633 - 16069) + z4 * 9633;
    let w4 = z3 * 9633 + z4 * (9633 - 3196);
    let sum = |a: i32, b: i32, z: i32| a.wrapping_add(b).wrapping_add(z);
    let odd = [
        sum(v1 * (12299 - 7373), v7 * -7373, w4),
        sum(v3 * (25172 - 20995), v5 * -20995, w3),
        sum(v5 * (16819 - 20995), v3 * -20995, w4),
        sum(v7 * (2446 - 7373), v1 * -7373, w3),
    ];

    let mut out = [0; 8];
    for i in 0..4 {
        out[i] = even[i].wrapping_add(odd[i]);
        out[7 - i] = even[i].wrapping_sub(odd[i]);
    }
    out
}

/// The bits of the first pass's results that the second takes.
fn between(value: i32) -> i16 {
    let shift = BITS - KEPT;
    ((i64::from(value) + (1 << (shift - 1))) >> shift) as i16
}

/// The sample of a result of the second pass: the high half of the word, then
/// rounded down to the sample's scale and clamped around 128.
fn sample(value: i32) -> u8 {
    let shift = BITS + KEPT + 3 - 16;
    let high = (value >> 16) as i16;
    let rounded = (i32::from(high) + (1 << (shift - 1))) >> shift;
    (rounded.clamp(-128, 127) + 128) as u8
}

/// The 64 samples of a block, rows top to bottom.
pub(super) fn samples(block: &Block, quantization: &[u16; 64]) -> [u8; 64] {
    let mut columns = [0i16; 64];
    for x in 0..8 {
        let dequantized =
            std::array::from_fn(|y| block[y * 8 + x].wrapping_mul(quantization[y * 8 + x] as i16));
        for (y, value) in pass(dequantized).into_iter().enumerate() {
            columns[y * 8 + x] = between(value);
        }
    }
    let mut out = [0; 64];
    for y in 0..8 {
        let row = std::array::from_fn(|x| columns[y * 8 + x]);
        for (x, value) in pass(row).into_iter().enumerate() {
            out[y * 8 + x] = sample(value);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_of_its_mean_alone_is_flat() {
        let mut block = [0; 64];
        block[0] = 40;
        assert_eq!(samples(&block, &[2; 64]), [138; 64]);
        block[0] = -2000;
        assert_eq!(samples(&block, &[1; 64]), [0; 64]);
        block[0] = 2000;
        assert_eq!(samples(&block, &[1; 64]), [255; 64]);
    }
}
