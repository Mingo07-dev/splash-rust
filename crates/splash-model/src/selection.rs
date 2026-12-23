//! Which tiles projections and expert passes run on Apple7/8.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/KernelSelection.cpp (Apache-2.0; see NOTICE). Changes: only the
//! Apple7/8 decode choice of up to 32 rows; the prefill tiles follow with prefill.

use crate::quant::{QuantFormat, TILE_ROWS};

/// Rows the column tile takes.
pub const COLUMN_ROWS: u32 = 2;
/// Rows the register and MMA decode tiles take.
pub const DECODE_ROWS: u32 = 32;
/// Rows of one lane of the register and MMA tiles.
pub const LANE_ROWS: u32 = 8;
/// The inputs a K split of the MMA tile must keep whole.
const MMA_UNIT: u32 = 32;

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

const MMA_TIERS: [SplitTier; 1] = [SplitTier {
    groups_per_core: 24,
    inputs: 512,
    splits: 8,
}];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeTile {
    /// `gguf_column_*`: one or two rows, unsplit.
    Column,
    /// `gguf_decode_sgf_*`: rows in `lanes` lanes of eight, K in `splits`.
    Register { lanes: u32, splits: u32 },
    /// `gguf_decode_mma_*`: the same, for the formats the register tile refuses.
    Mma { lanes: u32, splits: u32 },
}

/// The tile of a decode projection of `rows` rows to `outputs` values in all,
/// stored in `formats` one after another, or `None` where it needs a prefill
/// tile, which this port does not dispatch yet.
pub fn decode_tile(
    formats: &[&QuantFormat],
    rows: u32,
    outputs: u32,
    inputs: u32,
    cores: u32,
) -> Option<DecodeTile> {
    let lanes = rows.div_ceil(LANE_ROWS);
    let splits = |unit, tiers| k_splits(outputs, inputs, cores, unit, tiers);
    match rows {
        0 => None,
        1..=COLUMN_ROWS => Some(DecodeTile::Column),
        _ if rows > DECODE_ROWS => None,
        _ if formats.iter().all(|f| f.register_takes(inputs)) => {
            let unit = formats.iter().map(|f| f.register_unit()).max()?;
            Some(DecodeTile::Register {
                lanes,
                splits: splits(unit, &REGISTER_TIERS),
            })
        }
        _ => Some(DecodeTile::Mma {
            lanes,
            splits: splits(MMA_UNIT, &MMA_TIERS),
        }),
    }
}

/// Rows of the MMA tiles of an expert pass over `routes` routed rows: small
/// ones until the routes outnumber the experts.
pub fn expert_tile_rows(routes: u32, experts: u32) -> u32 {
    if routes <= experts { 8 } else { 32 }
}

fn k_splits(outputs: u32, inputs: u32, cores: u32, unit: u32, tiers: &[SplitTier]) -> u32 {
    let grid = outputs / TILE_ROWS;
    let mut splits = 1;
    while (inputs / unit).is_multiple_of(2 * splits)
        && tiers.iter().any(|t| {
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
        decode_tile(&[QuantFormat::of(t).unwrap()], rows, n, k, 32)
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
    fn a_format_the_register_tile_refuses_takes_the_mma_tile() {
        assert_eq!(
            tile(TensorType::F16, 3, 2048, 4096),
            Some(DecodeTile::Mma {
                lanes: 1,
                splits: 8
            })
        );
        // One refused part sends the whole projection there.
        let formats = [TensorType::Q8_0, TensorType::F16].map(|t| QuantFormat::of(t).unwrap());
        assert!(matches!(
            decode_tile(&formats, 16, 12_544, 2048, 32),
            Some(DecodeTile::Mma { lanes: 2, .. })
        ));
    }

    #[test]
    fn expert_tiles_grow_once_routes_outnumber_the_experts() {
        assert_eq!(expert_tile_rows(32 * 8, 256), 8);
        assert_eq!(expert_tile_rows(33 * 8, 256), 32);
    }

    #[test]
    fn more_rows_than_the_decode_tiles_take_have_no_tile_yet() {
        assert_eq!(tile(TensorType::Q8_0, 33, 8192, 2048), None);
        assert_eq!(tile(TensorType::F16, 33, 2048, 4096), None);
    }
}
