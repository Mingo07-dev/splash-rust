//! Which tile a decode projection runs on Apple7/8.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/KernelSelection.cpp (Apache-2.0; see NOTICE). Changes: only the
//! Apple7/8 decode choice of up to 32 rows; the MMA tiles follow with prefill.

use crate::quant::QuantFormat;

/// Rows the column tile takes.
pub const COLUMN_ROWS: u32 = 2;
/// Rows the register tile takes.
pub const REGISTER_ROWS: u32 = 32;
/// Rows of one lane of the register tile's input table.
pub const TABLE_ROWS: u32 = 8;

/// A tier asks for up to `splits` K partitions while the grid stays under
/// `groups_per_core` threadgroups a core and a partition keeps `inputs`.
struct SplitTier {
    groups_per_core: u32,
    inputs: u32,
    splits: u32,
}

const REGISTER_TIERS: [SplitTier; 3] = [
    SplitTier {
        groups_per_core: 4,
        inputs: 256,
        splits: 8,
    },
    SplitTier {
        groups_per_core: 32,
        inputs: 1024,
        splits: 8,
    },
    SplitTier {
        groups_per_core: 3,
        inputs: 512,
        splits: 16,
    },
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeTile {
    /// `gguf_column_*`: one or two rows, unsplit.
    Column,
    /// `gguf_decode_sgf_*`: rows in `lanes` lanes of eight, K in `splits`.
    Register { lanes: u32, splits: u32 },
}

/// The tile of a decode projection of `rows` rows, or `None` where it needs an
/// MMA tile, which this port does not dispatch yet.
pub fn decode_tile(
    format: &QuantFormat,
    rows: u32,
    outputs: u32,
    inputs: u32,
    cores: u32,
) -> Option<DecodeTile> {
    match rows {
        0 => None,
        1..=COLUMN_ROWS => Some(DecodeTile::Column),
        _ if rows <= REGISTER_ROWS && format.register_takes(inputs) => Some(DecodeTile::Register {
            lanes: rows.div_ceil(TABLE_ROWS),
            splits: register_splits(format, outputs, inputs, cores),
        }),
        _ => None,
    }
}

fn register_splits(format: &QuantFormat, outputs: u32, inputs: u32, cores: u32) -> u32 {
    let grid = outputs / crate::quant::TILE_ROWS;
    let mut splits = 1;
    while (inputs / format.register_unit()).is_multiple_of(2 * splits)
        && REGISTER_TIERS.iter().any(|t| {
            splits < t.splits
                && grid * splits < t.groups_per_core * cores
                && inputs / (2 * splits) >= t.inputs
        })
    {
        splits *= 2;
    }
    splits
}

#[cfg(test)]
mod tests {
    use super::*;
    use splash_gguf::TensorType;

    fn tile(t: TensorType, rows: u32, n: u32, k: u32) -> Option<DecodeTile> {
        decode_tile(QuantFormat::of(t).unwrap(), rows, n, k, 32)
    }

    #[test]
    fn one_and_two_rows_take_the_column_tile_whatever_the_format() {
        assert_eq!(
            tile(TensorType::Q8_0, 1, 8192, 2048),
            Some(DecodeTile::Column)
        );
        assert_eq!(
            tile(TensorType::F16, 2, 2048, 4096),
            Some(DecodeTile::Column)
        );
    }

    #[test]
    fn three_rows_take_the_register_tile_in_lanes_of_eight() {
        assert_eq!(
            tile(TensorType::Q8_0, 9, 8192, 256),
            Some(DecodeTile::Register {
                lanes: 2,
                splits: 1
            })
        );
    }

    #[test]
    fn small_grids_split_k_until_every_tier_is_satisfied() {
        // 512 outputs are 8 tiles: 8 splits reach the 256-input floor.
        assert_eq!(
            tile(TensorType::Q8_0, 3, 512, 2048),
            Some(DecodeTile::Register {
                lanes: 1,
                splits: 8
            })
        );
        // 8192 outputs are 128 tiles = 4 a core: only the 1024-input tier asks.
        assert_eq!(
            tile(TensorType::Q8_0, 3, 8192, 2048),
            Some(DecodeTile::Register {
                lanes: 1,
                splits: 2
            })
        );
    }

    #[test]
    fn rows_the_register_tile_refuses_have_no_tile_yet() {
        assert_eq!(tile(TensorType::F16, 3, 2048, 4096), None);
        assert_eq!(tile(TensorType::Q8_0, 33, 8192, 2048), None);
    }
}
