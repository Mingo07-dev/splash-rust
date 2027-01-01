//! The GPU storage of quantized rows: 64-row tiles split into two weight
//! planes and a metadata section.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/metal/abi/QuantFormat.h and runtime/model/GgufImageLayout.hpp
//! (Apache-2.0; see NOTICE). Changes: only the formats the models here store.

use splash_gguf::TensorType;

/// Rows of a tile; stored rows are a multiple of it.
pub const TILE_ROWS: u32 = 64;
/// Weights of a row that share one slot of a plane.
pub const GROUP: u32 = 32;

/// How the kernels store one type of weights. Plane bytes are per row and group of
/// 32 weights, metadata bytes per row and metadata unit.
#[derive(Debug, PartialEq, Eq)]
pub struct QuantFormat {
    /// `GGUF_FMT_*`.
    pub id: u32,
    /// The GGUF type stored so; affine groups and NVFP4 have none.
    pub dtype: Option<TensorType>,
    /// The name in `gguf_*_<name>` kernels.
    pub name: &'static str,
    pub plane0: u32,
    pub plane1: u32,
    pub meta: u32,
    /// Groups of 32 weights a metadata unit covers.
    pub meta_groups: u32,
    /// Whether the register decode tile takes the format.
    pub register: bool,
    /// Whether that tile reads sums of its inputs, for a zero point or a bias.
    pub sums: bool,
    /// Whether the wide decode tile takes the format.
    pub wide: bool,
}

#[rustfmt::skip]
const FORMATS: [QuantFormat; 14] = [
    QuantFormat { id: 0,  dtype: Some(TensorType::Q4_K),   name: "q4k",   plane0: 16, plane1: 0, meta: 16, meta_groups: 8, register: true, sums: true, wide: false },
    QuantFormat { id: 1,  dtype: Some(TensorType::IQ4_XS), name: "iq4xs", plane0: 16, plane1: 0, meta: 8,  meta_groups: 8, register: true, sums: false, wide: false },
    QuantFormat { id: 2,  dtype: Some(TensorType::IQ4_NL), name: "iq4nl", plane0: 16, plane1: 0, meta: 2,  meta_groups: 1, register: true, sums: false, wide: false },
    QuantFormat { id: 3,  dtype: Some(TensorType::Q5_K),   name: "q5k",   plane0: 16, plane1: 4, meta: 16, meta_groups: 8, register: true, sums: true, wide: false },
    QuantFormat { id: 4,  dtype: Some(TensorType::Q6_K),   name: "q6k",   plane0: 16, plane1: 8, meta: 20, meta_groups: 8, register: true, sums: true, wide: false },
    QuantFormat { id: 6,  dtype: Some(TensorType::Q8_0),   name: "q80",   plane0: 32, plane1: 0, meta: 2,  meta_groups: 1, register: true, sums: false, wide: true },
    QuantFormat { id: 7,  dtype: Some(TensorType::IQ3_S),  name: "iq3s",  plane0: 16, plane1: 0, meta: 2,  meta_groups: 8, register: true, sums: false, wide: false },
    QuantFormat { id: 9,  dtype: Some(TensorType::IQ3_XXS), name: "iq3xxs", plane0: 8, plane1: 4, meta: 2, meta_groups: 8, register: true, sums: false, wide: false },
    QuantFormat { id: 10, dtype: Some(TensorType::IQ2_XXS), name: "iq2xxs", plane0: 8, plane1: 0, meta: 2, meta_groups: 8, register: true, sums: false, wide: false },
    QuantFormat { id: 11, dtype: Some(TensorType::IQ2_XS), name: "iq2xs", plane0: 8,  plane1: 1, meta: 2,  meta_groups: 8, register: true, sums: false, wide: false },
    QuantFormat { id: 12, dtype: Some(TensorType::IQ2_S),  name: "iq2s",  plane0: 8,  plane1: 2, meta: 2,  meta_groups: 8, register: true, sums: false, wide: false },
    QuantFormat { id: 16, dtype: Some(TensorType::Q4_1),   name: "q41",   plane0: 16, plane1: 0, meta: 4,  meta_groups: 1, register: true, sums: true, wide: false },
    QuantFormat { id: 41, dtype: Some(TensorType::BF16),   name: "bf16",  plane0: 64, plane1: 0, meta: 4,  meta_groups: 8, register: true, sums: false, wide: false },
    QuantFormat { id: 42, dtype: Some(TensorType::F16),    name: "f16",   plane0: 64, plane1: 0, meta: 4,  meta_groups: 8, register: false, sums: false, wide: true },
];

/// Groups of 64 weights in 4-bit steps of a scale over a bias, both bf16
/// ([`crate::affine`]).
pub static AFFINE4: QuantFormat = QuantFormat {
    id: 26,
    dtype: None,
    name: "af4g64",
    plane0: 16,
    plane1: 0,
    meta: 4,
    meta_groups: 2,
    register: true,
    sums: true,
    wide: false,
};

/// E2M1 codes with an E4M3 scale for each 16 weights and one in fp32
/// ([`crate::nvfp4`]).
pub static NVFP4: QuantFormat = QuantFormat {
    id: 37,
    dtype: None,
    name: "nvfp4",
    plane0: 16,
    plane1: 0,
    meta: 20,
    meta_groups: 8,
    register: true,
    sums: false,
    wide: true,
};

/// Q4_K whose blocks have one scale and one minimum for all their 256 weights,
/// as calibrated models keep them: stored alike, but the wide tile takes it.
pub static UNIFORM_Q4_K: QuantFormat = QuantFormat {
    id: 0,
    dtype: Some(TensorType::Q4_K),
    name: "q4k",
    plane0: 16,
    plane1: 0,
    meta: 16,
    meta_groups: 8,
    register: true,
    sums: true,
    wide: true,
};

/// Bytes of a stored Q4_K block: a scale and a minimum in f16, six bits of each
/// for every 32 weights, then the codes.
const Q4_K_BLOCK: usize = 2 + 2 + 12 + 128;

/// Whether every block of stored Q4_K rows has the same six bits for its eight
/// scales, and for its eight minima.
pub fn is_uniform_q4_k(rows: &[u8]) -> bool {
    let (blocks, rest) = rows.as_chunks::<Q4_K_BLOCK>();
    rest.is_empty()
        && blocks.iter().all(|block| {
            let word = |at: usize| u32::from_le_bytes(block[at..at + 4].try_into().unwrap());
            let (scale, minimum) = (block[4] & 63, block[8] & 63);
            // The last four of each have their high bits beside the first four.
            let first = |bits: u8| u32::from(bits | (bits >> 4) << 6) * 0x0101_0101;
            let last = u32::from(scale & 15 | (minimum & 15) << 4) * 0x0101_0101;
            [word(4), word(8), word(12)] == [first(scale), first(minimum), last]
        })
}

/// Byte lengths of an image's sections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneLayout {
    pub plane0: usize,
    pub plane1: usize,
    pub meta: usize,
}

impl QuantFormat {
    pub fn of(dtype: TensorType) -> Option<&'static Self> {
        FORMATS.iter().find(|f| f.dtype == Some(dtype))
    }

    /// The sections of `rows` x `columns` weights. `columns` is a multiple of
    /// the format's metadata unit.
    pub fn layout(&self, rows: u32, columns: u32) -> PlaneLayout {
        let groups = rows as usize * (columns / GROUP) as usize;
        PlaneLayout {
            plane0: groups * self.plane0 as usize,
            plane1: groups * self.plane1 as usize,
            meta: groups / self.meta_groups as usize * self.meta as usize,
        }
    }

    /// Whether the register decode tile takes rows of `columns` weights.
    pub fn register_takes(&self, columns: u32) -> bool {
        self.register && columns.is_multiple_of(self.register_unit())
    }

    /// Whether the weights are [`UNIFORM_Q4_K`].
    pub fn is_uniform(&self) -> bool {
        *self == UNIFORM_Q4_K
    }

    /// Whether the wide tile reads the format a block of 256 weights at a time,
    /// from the register tile's bindings.
    pub fn is_wide_by_blocks(&self) -> bool {
        self.is_uniform() || *self == NVFP4
    }

    /// Whether the weights are affine groups, whose tiles split K by a law of
    /// their own.
    pub fn is_affine(&self) -> bool {
        *self == AFFINE4
    }

    /// Bits a stored weight takes, in sixteenths.
    pub fn bits16(&self) -> u32 {
        let group = self.plane0 + self.plane1;
        // A group of 32 weights: 8 bits a byte, over 32, times 16.
        4 * group + 4 * self.meta / self.meta_groups
    }

    /// Whether an expert gate/up pass of `tile_rows`-row tiles splits K when all
    /// its formats do (`moe_mma_split_format`).
    pub fn splits_expert_columns(&self, tile_rows: u32) -> bool {
        tile_rows == 8
            && matches!(
                self.dtype,
                Some(TensorType::IQ4_NL | TensorType::Q5_K | TensorType::Q8_0)
            )
    }

    /// The inputs the register tile reads at a time.
    fn register_unit(&self) -> u32 {
        if self.meta_groups > 1 { 256 } else { 64 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q6_k_layout_counts_both_planes_and_block_metadata() {
        let q6k = QuantFormat::of(TensorType::Q6_K).unwrap();
        // One 64-row tile of 256 weights: 8 groups a row, one metadata unit.
        assert_eq!(
            q6k.layout(64, 256),
            PlaneLayout {
                plane0: 64 * 8 * 16,
                plane1: 64 * 8 * 8,
                meta: 64 * 20
            }
        );
    }

    #[test]
    fn iq3_xxs_keeps_grid_indices_then_signs_and_scales() {
        let iq3xxs = QuantFormat::of(TensorType::IQ3_XXS).unwrap();
        // One tile of the 768 inputs of a NemoChonk expert.
        assert_eq!(
            iq3xxs.layout(64, 768),
            PlaneLayout {
                plane0: 64 * 24 * 8,
                plane1: 64 * 24 * 4,
                meta: 64 * 3 * 2
            }
        );
        assert!(iq3xxs.register_takes(768));
    }

    #[test]
    fn q4_1_keeps_a_scale_and_a_minimum_for_each_group() {
        let q41 = QuantFormat::of(TensorType::Q4_1).unwrap();
        // One tile of one Muse Glimmer vision row's 48 groups.
        assert_eq!(
            q41.layout(64, 1536),
            PlaneLayout {
                plane0: 64 * 48 * 16,
                plane1: 0,
                meta: 64 * 48 * 4
            }
        );
        assert!(q41.register_takes(64));
    }

    #[test]
    fn register_tile_takes_whole_units_of_every_format_but_f16() {
        let takes = |t, k| QuantFormat::of(t).unwrap().register_takes(k);
        assert!(takes(TensorType::Q8_0, 64));
        assert!(!takes(TensorType::Q8_0, 32));
        assert!(!takes(TensorType::Q4_K, 128));
        assert!(!takes(TensorType::F16, 256));
    }

    #[test]
    fn expert_columns_split_in_eight_row_tiles_of_some_formats() {
        let splits = |t, rows| QuantFormat::of(t).unwrap().splits_expert_columns(rows);
        assert!(splits(TensorType::Q8_0, 8) && splits(TensorType::Q5_K, 8));
        assert!(!splits(TensorType::Q8_0, 32));
        assert!(!splits(TensorType::Q4_K, 8) && !splits(TensorType::Q6_K, 8));
    }

    #[test]
    fn stored_bits_count_the_metadata() {
        let bits = |f: &QuantFormat| f64::from(f.bits16()) / 16.0;
        assert_eq!(bits(&AFFINE4), 4.5);
        assert_eq!(bits(QuantFormat::of(TensorType::Q8_0).unwrap()), 8.5);
    }

    /// The Q4_K block of these scales and minima, its codes all ones.
    fn q4_k_block(scales: [u8; 8], minima: [u8; 8]) -> Vec<u8> {
        let mut block = vec![0xff; Q4_K_BLOCK];
        for i in 0..4 {
            block[4 + i] = scales[i] | (scales[i + 4] >> 4) << 6;
            block[8 + i] = minima[i] | (minima[i + 4] >> 4) << 6;
            block[12 + i] = scales[i + 4] & 15 | (minima[i + 4] & 15) << 4;
        }
        block
    }

    #[test]
    fn blocks_of_equal_scales_and_minima_are_uniform() {
        for (scale, minimum) in [(63, 63), (1, 0), (0b01_0110, 0b10_1001)] {
            let block = q4_k_block([scale; 8], [minimum; 8]);
            assert!(is_uniform_q4_k(&block), "{scale} and {minimum}");
        }
    }

    #[test]
    fn one_other_scale_or_minimum_is_not_uniform() {
        let same = q4_k_block([42; 8], [21; 8]);
        for at in 0..8 {
            // Other in the lowest bit, and in the highest.
            for bit in [1, 32] {
                let mut other = [42; 8];
                other[at] ^= bit;
                let scales = [same.clone(), q4_k_block(other, [21; 8])].concat();
                assert!(!is_uniform_q4_k(&scales), "scale {at}");
                let mut other = [21; 8];
                other[at] ^= bit;
                let minima = [same.clone(), q4_k_block([42; 8], other)].concat();
                assert!(!is_uniform_q4_k(&minima), "minimum {at}");
            }
        }
    }

    #[test]
    fn uniform_q4_k_is_stored_as_any() {
        let q4k = QuantFormat::of(TensorType::Q4_K).unwrap();
        assert!(!q4k.is_uniform());
        let wide = QuantFormat { wide: true, ..*q4k };
        assert_eq!(wide, UNIFORM_Q4_K);
    }

    #[test]
    fn affine_groups_fill_register_units_of_256_inputs() {
        assert!(AFFINE4.register_takes(2048) && !AFFINE4.register_takes(128));
    }

    #[test]
    fn planes_hold_the_bytes_of_the_grid_types() {
        use TensorType::{IQ2_S, IQ2_XS, IQ2_XXS, IQ3_XXS, IQ4_XS};
        // Not of IQ3_S, whose groups of 13.5 bytes are padded to 16.
        for dtype in [IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_XS] {
            let layout = QuantFormat::of(dtype).unwrap().layout(64, 256);
            let bytes = layout.plane0 + layout.plane1 + layout.meta;
            assert_eq!(bytes, 64 * dtype.type_size() as usize, "{dtype:?}");
        }
    }

    #[test]
    fn float32_has_no_plane_format() {
        assert!(QuantFormat::of(TensorType::F32).is_none());
    }
}
