//! The GPU storage of quantized rows: 64-row tiles split into two weight
//! planes and a metadata section.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/metal/abi/QuantFormat.h and runtime/model/GgufImageLayout.hpp
//! (Apache-2.0; see NOTICE). Changes: only the formats M6 Cyber stores.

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
    /// The GGUF type stored so; affine groups have none.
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
const FORMATS: [QuantFormat; 7] = [
    QuantFormat { id: 0,  dtype: Some(TensorType::Q4_K),   name: "q4k",   plane0: 16, plane1: 0, meta: 16, meta_groups: 8, register: true, sums: true, wide: false },
    QuantFormat { id: 2,  dtype: Some(TensorType::IQ4_NL), name: "iq4nl", plane0: 16, plane1: 0, meta: 2,  meta_groups: 1, register: true, sums: false, wide: false },
    QuantFormat { id: 3,  dtype: Some(TensorType::Q5_K),   name: "q5k",   plane0: 16, plane1: 4, meta: 16, meta_groups: 8, register: true, sums: true, wide: false },
    QuantFormat { id: 4,  dtype: Some(TensorType::Q6_K),   name: "q6k",   plane0: 16, plane1: 8, meta: 20, meta_groups: 8, register: true, sums: true, wide: false },
    QuantFormat { id: 6,  dtype: Some(TensorType::Q8_0),   name: "q80",   plane0: 32, plane1: 0, meta: 2,  meta_groups: 1, register: true, sums: false, wide: true },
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

    /// Whether the weights are affine groups, whose tiles split K by a law of
    /// their own.
    pub fn is_affine(&self) -> bool {
        self.dtype.is_none()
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

    /// The inputs a K split of the register tile must keep whole.
    pub fn register_unit(&self) -> u32 {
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

    #[test]
    fn affine_groups_fill_register_units_of_256_inputs() {
        assert!(AFFINE4.register_takes(2048) && !AFFINE4.register_takes(128));
    }

    #[test]
    fn float32_has_no_plane_format() {
        assert!(QuantFormat::of(TensorType::F32).is_none());
    }
}
