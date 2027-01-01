//! Which tiles projections and expert passes run on Apple7/8.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/KernelSelection.cpp (Apache-2.0; see NOTICE). Changes: only the
//! Apple7/8 choices, and past 32 rows only the one for prompts.

use crate::quant::{GROUP, QuantFormat, TILE_ROWS};

/// Rows the column tile takes.
pub const COLUMN_ROWS: u32 = 2;
/// Rows the register and MMA decode tiles take.
pub const DECODE_ROWS: u32 = 32;
/// Rows of one lane of the register and MMA tiles.
pub const LANE_ROWS: u32 = 8;
/// Rows of one tile of a prompt's projections.
pub const PREFILL_ROWS: u32 = 64;
/// K splits only where its blocks of this many inputs divide by the splits.
const SPLIT_UNIT: u32 = 32;
/// The fewest outputs and inputs of the wide tile, and the bytes of weights an
/// input is read by where it is fastest (measured on an M1 Max).
const WIDE_LEAST: u32 = 2048;
/// What the inputs of its even splits are a multiple of.
const WIDE_UNIT: u32 = 1024;
const WIDE_SPREAD: u32 = 16_384;

/// Whether the rows of a step may sum in an order that depends on how many they
/// are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RowMode {
    /// The tiles upstream picks by the number of rows.
    #[default]
    Shared,
    /// The same tiles for any number of rows up to [`DECODE_ROWS`]: a row's
    /// bits are those it would have alone.
    Independent,
}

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

const PREFILL_TIERS: [SplitTier; 1] = [SplitTier {
    groups_per_core: 8,
    inputs: 512,
    splits: 8,
}];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearTile {
    /// `gguf_column_*`: one or two rows, unsplit.
    Column,
    /// `gguf_decode_sgf_*`: rows in `lanes` lanes of eight, K in `splits`.
    Register { lanes: u32, splits: u32 },
    /// `gguf_decode_mma_*`: the same, for the formats the register tile refuses.
    Mma { lanes: u32, splits: u32 },
    /// `gguf_decode_wide_*`: four fragments of eight columns a simdgroup, on the
    /// register tile's table; of our own, so only where rows are independent.
    Wide { lanes: u32, splits: u32 },
    /// `gguf_prefill_mma_*`: a prompt's rows in `tiles` of [`PREFILL_ROWS`].
    Prefill { tiles: u32, splits: u32 },
}

impl LinearTile {
    /// Whether the tile reads its input from the F32 table.
    pub fn reads_table(self) -> bool {
        matches!(self, Self::Register { .. } | Self::Wide { .. })
    }
}

/// K partitions of an affine projection keep this many inputs, and are this many
/// at most.
const AFFINE_PARTITION_INPUTS: u32 = 1024;
const AFFINE_MOST_SPLITS: u32 = 16;

/// The tile of a projection of `rows` rows to `outputs` values in all, stored
/// in `formats` one after another, or `None` without rows.
pub fn linear_tile(
    mode: RowMode,
    formats: &[&QuantFormat],
    rows: u32,
    outputs: u32,
    inputs: u32,
    cores: u32,
) -> Option<LinearTile> {
    let lanes = rows.div_ceil(LANE_ROWS);
    let splits = |tiers| k_splits(outputs / TILE_ROWS, inputs, cores, tiers);
    match rows {
        0 => None,
        1..=COLUMN_ROWS if mode == RowMode::Shared => Some(LinearTile::Column),
        _ if rows > DECODE_ROWS => {
            let tiles = rows.div_ceil(PREFILL_ROWS);
            let grid = tiles * (outputs / TILE_ROWS);
            Some(LinearTile::Prefill {
                tiles,
                splits: k_splits(grid, inputs, cores, &PREFILL_TIERS),
            })
        }
        _ if mode == RowMode::Independent && takes_wide(formats, outputs, inputs) => {
            // NemoChonk's 3072 inputs too are split as on the register tile,
            // whose bits they keep.
            let odd = !inputs.is_multiple_of(WIDE_LEAST);
            let splits = if odd || formats.iter().all(|f| f.is_wide_by_blocks()) {
                splits(&REGISTER_TIERS)
            } else {
                wide_splits(formats, outputs)
            };
            Some(LinearTile::Wide { lanes, splits })
        }
        _ if formats.iter().all(|f| f.register_takes(inputs)) => {
            let splits = if formats.iter().all(|f| f.is_affine()) {
                let bits16 = formats.iter().map(|f| f.bits16()).max()?;
                affine_splits(outputs, inputs, bits16, cores)
            } else {
                splits(&REGISTER_TIERS)
            };
            Some(LinearTile::Register { lanes, splits })
        }
        _ => Some(LinearTile::Mma {
            lanes,
            splits: splits(&MMA_TIERS),
        }),
    }
}

/// Whether the wide tile takes the projection: it is the fastest where both
/// sides are long. Blocks of 256 are split whole, whatever their number; the
/// other formats evenly.
fn takes_wide(formats: &[&QuantFormat], outputs: u32, inputs: u32) -> bool {
    let whole = if formats.iter().all(|f| f.is_wide_by_blocks()) {
        formats.iter().all(|f| f.register_takes(inputs))
    } else {
        inputs.is_multiple_of(WIDE_UNIT) && !formats.iter().any(|f| f.is_wide_by_blocks())
    };
    whole && formats.iter().all(|f| f.wide) && outputs >= WIDE_LEAST && inputs >= WIDE_LEAST
}

/// Whether a segment of `outputs` columns of a projection on the wide tile
/// takes the register tile, faster for a narrow one, on the same table and
/// splits.
pub fn is_narrow_segment(format: &QuantFormat, outputs: u32) -> bool {
    format.register && outputs < WIDE_LEAST
}

/// The K splits of the wide tile: as few as have it read [`WIDE_SPREAD`] bytes
/// an input.
fn wide_splits(formats: &[&QuantFormat], outputs: u32) -> u32 {
    let bytes = |f: &&QuantFormat| outputs * f.plane0 / GROUP;
    let bytes = formats.iter().map(bytes).min().unwrap_or(outputs);
    WIDE_SPREAD.div_ceil(bytes).next_power_of_two()
}

/// Rows of the MMA tiles of an expert pass over `routes` routed rows: small
/// ones until the routes outnumber the experts.
pub fn expert_tile_rows(routes: u32, experts: u32) -> u32 {
    if routes <= experts { 8 } else { 32 }
}

/// K partitions of a grid of `grid` threadgroups.
fn k_splits(grid: u32, inputs: u32, cores: u32, tiers: &[SplitTier]) -> u32 {
    let mut splits = 1;
    while (inputs / SPLIT_UNIT).is_multiple_of(2 * splits)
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

/// K partitions of an affine projection on the register tile: those of least
/// time, whatever the rows, the fewest where they tie.
fn affine_splits(outputs: u32, inputs: u32, bits16: u32, cores: u32) -> u32 {
    let blocks = inputs / 32;
    let mut best = (u64::MAX, 1);
    let mut splits = 1;
    while splits <= AFFINE_MOST_SPLITS
        && blocks.is_multiple_of(splits)
        && (splits == 1 || inputs / splits >= AFFINE_PARTITION_INPUTS)
    {
        let groups = outputs / TILE_ROWS * splits;
        let time = affine_time(groups, blocks / splits, splits, bits16, cores);
        best = best.min((time, splits));
        splits *= 2;
    }
    best.1
}

/// The bits a core streams while the grid's `groups` threadgroups run in waves
/// of 12 a core, `steps` blocks of 32 inputs each. A wave takes at least the
/// time of 10 threadgroups a core, or 6 after another wave; split ones also
/// store their partial sums of one lane, which the last reads back.
fn affine_time(groups: u32, steps: u32, splits: u32, bits16: u32, cores: u32) -> u64 {
    const RESIDENT: u32 = 12;
    let waves = groups.div_ceil(cores).div_ceil(RESIDENT);
    let full = (waves - 1) * RESIDENT * cores;
    let floor = if waves > 1 { 6 } else { 10 } * cores;
    let streamed = full + (groups - full).max(floor);
    let step_bits = u64::from(TILE_ROWS * 32 * bits16 / 16);
    let partial_bits = if splits > 1 {
        2 * u64::from(LANE_ROWS * TILE_ROWS * 32)
    } else {
        0
    };
    u64::from(steps) * step_bits * u64::from(streamed) + u64::from(groups) * partial_bits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{AFFINE4, NVFP4, UNIFORM_Q4_K};
    use splash_gguf::TensorType;

    fn tile(t: TensorType, rows: u32, n: u32, k: u32) -> Option<LinearTile> {
        linear_tile(
            RowMode::Shared,
            &[QuantFormat::of(t).unwrap()],
            rows,
            n,
            k,
            32,
        )
    }

    #[test]
    fn one_and_two_rows_take_the_column_tile_whatever_the_format() {
        assert_eq!(
            tile(TensorType::Q8_0, 1, 8192, 2048),
            Some(LinearTile::Column)
        );
        assert_eq!(
            tile(TensorType::F16, 2, 2048, 4096),
            Some(LinearTile::Column)
        );
    }

    #[test]
    fn three_rows_take_the_register_tile_in_lanes_of_eight() {
        assert_eq!(
            tile(TensorType::Q8_0, 9, 8192, 256),
            Some(LinearTile::Register {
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
            Some(LinearTile::Register {
                lanes: 1,
                splits: 8
            })
        );
        // 8192 outputs are 128 tiles = 4 a core: only the 1024-input tier asks.
        assert_eq!(
            tile(TensorType::Q8_0, 3, 8192, 2048),
            Some(LinearTile::Register {
                lanes: 1,
                splits: 2
            })
        );
    }

    /// The splits of the register tile's `outputs` x `inputs` projections.
    fn register_splits(t: TensorType, outputs: u32, inputs: u32) -> u32 {
        match tile(t, 3, outputs, inputs) {
            Some(LinearTile::Register { splits, .. }) => splits,
            other => panic!("{outputs} x {inputs} on {other:?}"),
        }
    }

    #[test]
    fn m6_shapes_keep_their_register_splits() {
        for (n, k, splits) in [
            (256, 8192, 16),
            (512, 2048, 8),
            (2048, 512, 2),
            (2048, 2048, 4),
            (2048, 4096, 4),
            (8192, 256, 1),
            (8192, 2048, 2),
            (9216, 2048, 2),
            (12_352, 2048, 2),
            (248_320, 2048, 1),
        ] {
            for t in [TensorType::Q8_0, TensorType::Q6_K] {
                assert_eq!(register_splits(t, n, k), splits, "{n} x {k} {}", t.name());
            }
        }
    }

    #[test]
    fn glimmer_shapes_split_as_upstream() {
        for (n, k, splits) in [
            (8704, 6656, 4),
            (6656, 4096, 4),
            (19_968, 6656, 4),
            (6656, 19_968, 8),
            (202_048, 6656, 1),
        ] {
            let got = register_splits(TensorType::Q4_K, n, k);
            assert_eq!(got, splits, "{n} x {k}");
        }
        // A prompt's grid grows with its tiles of rows.
        for (n, k, splits) in [
            (8704, 6656, [2, 1, 1]),
            (6656, 4096, [4, 2, 1]),
            (19_968, 6656, [1, 1, 1]),
            (6656, 19_968, [4, 2, 1]),
        ] {
            let got = [64, 128, 192].map(|rows| match tile(TensorType::Q4_K, rows, n, k) {
                Some(LinearTile::Prefill { splits, .. }) => splits,
                other => panic!("{n} x {k} on {other:?}"),
            });
            assert_eq!(got, splits, "{n} x {k}");
        }
    }

    #[test]
    fn affine_splits_do_not_depend_on_the_rows() {
        let tile = |rows, n, k| linear_tile(RowMode::Independent, &[&AFFINE4], rows, n, k, 32);
        for (n, k, splits) in [
            // The draft's projections: q+k+v, output, gate, down, captures.
            (2560, 2048, 2),
            (2048, 2048, 2),
            (6144, 2048, 2),
            (2048, 6144, 4),
            (2048, 10_240, 8),
        ] {
            for (rows, lanes) in [(1, 1), (8, 1), (32, 4)] {
                assert_eq!(
                    tile(rows, n, k),
                    Some(LinearTile::Register { lanes, splits }),
                    "{n} x {k}"
                );
            }
        }
    }

    #[test]
    fn a_format_the_register_tile_refuses_takes_the_mma_tile() {
        assert_eq!(
            tile(TensorType::F16, 3, 2048, 4096),
            Some(LinearTile::Mma {
                lanes: 1,
                splits: 8
            })
        );
        // One refused part sends the whole projection there.
        let formats = [TensorType::Q8_0, TensorType::F16].map(|t| QuantFormat::of(t).unwrap());
        assert!(matches!(
            linear_tile(RowMode::Shared, &formats, 16, 12_544, 2048, 32),
            Some(LinearTile::Mma { lanes: 2, .. })
        ));
    }

    #[test]
    fn independent_rows_take_the_wide_tile_where_both_sides_are_long() {
        let tile = |t, n, k| {
            let format = QuantFormat::of(t).unwrap();
            linear_tile(RowMode::Independent, &[format], 9, n, k, 32)
        };
        for (t, n, k, splits) in [
            (TensorType::Q8_0, 12_288, 2048, 2),
            (TensorType::Q8_0, 8192, 2048, 2),
            (TensorType::Q8_0, 2048, 4096, 8),
            (TensorType::F16, 2048, 4096, 4),
        ] {
            let wide = LinearTile::Wide { lanes: 2, splits };
            assert_eq!(tile(t, n, k), Some(wide), "{n} x {k}");
        }
        for (t, n, k) in [
            (TensorType::Q8_0, 512, 2048),
            (TensorType::Q8_0, 2048, 512),
            (TensorType::Q6_K, 248_320, 2048),
        ] {
            let tile = tile(t, n, k);
            assert!(
                matches!(tile, Some(LinearTile::Register { .. })),
                "{n} x {k}"
            );
        }
    }

    #[test]
    fn nemochonk_shapes_take_the_wide_tile_in_the_register_tiles_splits() {
        for (n, k, splits) in [
            (18_432, 3072, 2),
            (12_288, 3072, 2),
            (4608, 3072, 2),
            (4096, 3072, 2),
            (262_144, 3072, 1),
        ] {
            assert_eq!(register_splits(TensorType::Q8_0, n, k), splits, "{n} x {k}");
            let format = QuantFormat::of(TensorType::Q8_0).unwrap();
            let tile = linear_tile(RowMode::Independent, &[format], 1, n, k, 32);
            let wide = LinearTile::Wide { lanes: 1, splits };
            assert_eq!(tile, Some(wide), "{n} x {k}");
        }
    }

    #[test]
    fn nvfp4_takes_the_wide_tile_only_where_rows_are_independent() {
        let tile = |mode, rows, n, k| linear_tile(mode, &[&NVFP4], rows, n, k, 24);
        for (n, k, splits) in [(19_968, 6656, 4), (6656, 19_968, 8), (202_048, 6656, 1)] {
            let wide = LinearTile::Wide { lanes: 1, splits };
            assert_eq!(tile(RowMode::Independent, 8, n, k), Some(wide), "{n} x {k}");
            let register = LinearTile::Register { lanes: 1, splits };
            assert_eq!(tile(RowMode::Shared, 8, n, k), Some(register), "{n} x {k}");
        }
    }

    #[test]
    fn uniform_q4_k_takes_the_wide_tile_in_the_register_tiles_splits() {
        let tile = |mode, format, rows, n, k| linear_tile(mode, &[format], rows, n, k, 24);
        let q4k = QuantFormat::of(TensorType::Q4_K).unwrap();
        for (n, k, splits) in [
            (8704, 6656, 4),
            (6656, 4096, 4),
            (19_968, 6656, 4),
            (6656, 19_968, 8),
            (202_048, 6656, 1),
            // The draft's own: q+k+v, k+v and the captures.
            (6144, 6656, 4),
            (2048, 6656, 4),
            (6656, 33_280, 8),
        ] {
            for (rows, lanes) in [(1, 1), (8, 1), (20, 3)] {
                let independent = |format| tile(RowMode::Independent, format, rows, n, k);
                let wide = LinearTile::Wide { lanes, splits };
                assert_eq!(independent(&UNIFORM_Q4_K), Some(wide), "{n} x {k}");
                let register = LinearTile::Register { lanes, splits };
                assert_eq!(independent(q4k), Some(register), "{n} x {k}");
            }
            // Where rows share upstream's tiles, and a prompt's.
            for (mode, rows) in [(RowMode::Shared, 8), (RowMode::Independent, 64)] {
                let uniform = tile(mode, &UNIFORM_Q4_K, rows, n, k);
                assert_eq!(uniform, tile(mode, q4k, rows, n, k), "{n} x {k}");
            }
        }
    }

    #[test]
    fn expert_tiles_grow_once_routes_outnumber_the_experts() {
        assert_eq!(expert_tile_rows(32 * 8, 256), 8);
        assert_eq!(expert_tile_rows(33 * 8, 256), 32);
    }

    #[test]
    fn more_rows_than_the_decode_tiles_take_run_the_prefill_tile() {
        // 128 column tiles are 4 a core, twice that the tier's 8.
        for (rows, tiles, splits) in [(33, 1, 2), (64, 1, 2), (65, 2, 1)] {
            assert_eq!(
                tile(TensorType::Q8_0, rows, 8192, 2048),
                Some(LinearTile::Prefill { tiles, splits })
            );
        }
        assert_eq!(tile(TensorType::Q8_0, 0, 8192, 2048), None);
    }
}
