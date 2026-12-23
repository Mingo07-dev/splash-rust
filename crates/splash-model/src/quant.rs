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

/// How the kernels store one GGUF type. Plane bytes are per row and group of
/// 32 weights, metadata bytes per row and metadata unit.
#[derive(Debug, PartialEq, Eq)]
pub struct QuantFormat {
    /// `GGUF_FMT_*`.
    pub id: u32,
    pub dtype: TensorType,
    /// The name in `gguf_*_<name>` kernels.
    pub name: &'static str,
    pub plane0: u32,
    pub plane1: u32,
    pub meta: u32,
    /// Groups of 32 weights a metadata unit covers.
    pub meta_groups: u32,
    /// Whether the register decode tile takes the format.
    pub register: bool,
}

#[rustfmt::skip]
const FORMATS: [QuantFormat; 7] = [
    QuantFormat { id: 0,  dtype: TensorType::Q4_K,   name: "q4k",   plane0: 16, plane1: 0, meta: 16, meta_groups: 8, register: true },
    QuantFormat { id: 2,  dtype: TensorType::IQ4_NL, name: "iq4nl", plane0: 16, plane1: 0, meta: 2,  meta_groups: 1, register: true },
    QuantFormat { id: 3,  dtype: TensorType::Q5_K,   name: "q5k",   plane0: 16, plane1: 4, meta: 16, meta_groups: 8, register: true },
    QuantFormat { id: 4,  dtype: TensorType::Q6_K,   name: "q6k",   plane0: 16, plane1: 8, meta: 20, meta_groups: 8, register: true },
    QuantFormat { id: 6,  dtype: TensorType::Q8_0,   name: "q80",   plane0: 32, plane1: 0, meta: 2,  meta_groups: 1, register: true },
    QuantFormat { id: 41, dtype: TensorType::BF16,   name: "bf16",  plane0: 64, plane1: 0, meta: 4,  meta_groups: 8, register: true },
    QuantFormat { id: 42, dtype: TensorType::F16,    name: "f16",   plane0: 64, plane1: 0, meta: 4,  meta_groups: 8, register: false },
];

/// Byte lengths of an image's sections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneLayout {
    pub plane0: usize,
    pub plane1: usize,
    pub meta: usize,
}

impl QuantFormat {
    pub fn of(dtype: TensorType) -> Option<&'static Self> {
        FORMATS.iter().find(|f| f.dtype == dtype)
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

    /// Whether an expert gate/up pass of `tile_rows`-row tiles splits K when all
    /// its formats do (`moe_mma_split_format`).
    pub fn splits_expert_columns(&self, tile_rows: u32) -> bool {
        tile_rows == 8
            && matches!(
                self.dtype,
                TensorType::IQ4_NL | TensorType::Q5_K | TensorType::Q8_0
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
    fn float32_has_no_plane_format() {
        assert!(QuantFormat::of(TensorType::F32).is_none());
    }
}
