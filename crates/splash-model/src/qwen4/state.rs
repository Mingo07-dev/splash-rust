//! What the GDN layers carry from step to step.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/metal/abi/GDN.h and runtime/ops/GDN.cpp (Apache-2.0; see NOTICE).
//! Changes: a lane's cells and tape slots turn together, in one type.
//!
//! Which of a step's rows a lane accepts is known only after the step. So a
//! step leaves its rows on the lane's tape and writes the state from before
//! them; the lane's next step folds the accepted rows in first.

use splash_metal::{Buffer, Device, Storage};

use super::Dimensions;
use crate::ops::{Block, MAX_BLOCK_ROWS};
use crate::{ModelError, Result};

/// Alignment of a layer's part of a cell.
const SECTION: usize = 16 * 1024;
const TAPE_ALIGNMENT: usize = 16;

/// Where the GDN layers' parts of a cell and of a tape slot are, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnLayout {
    pub layers: usize,
    /// A layer's carried convolution rows; every layer's come first.
    pub convolution_layer: usize,
    /// A layer's fp32 recurrent state.
    pub recurrent_layer: usize,
    pub tape_layer: usize,
}

impl GdnLayout {
    pub fn new(dims: &Dimensions) -> Self {
        let columns = |c: u32| c as usize;
        let qkv = columns(dims.gdn_qkv_width());
        let heads = columns(dims.gdn_value_heads);
        let key_values = columns(dims.gdn_key_width() + dims.gdn_value_width());
        let recurrent = columns(dims.gdn_value_width()) * columns(dims.gdn_head) * 4;
        // Convolution inputs, keys, values and beta in bf16, decay in fp32.
        let tape_row = (qkv + key_values + heads) * 2 + heads * 4;
        Self {
            layers: columns(dims.gdn_layers()),
            convolution_layer: (columns(dims.conv_taps - 1) * qkv * 2).next_multiple_of(SECTION),
            recurrent_layer: recurrent.next_multiple_of(SECTION),
            tape_layer: (columns(MAX_BLOCK_ROWS) * tape_row).next_multiple_of(TAPE_ALIGNMENT),
        }
    }

    /// Where the recurrent states start.
    pub fn convolution_state(&self) -> usize {
        self.layers * self.convolution_layer
    }

    fn cell(&self) -> usize {
        self.convolution_state() + self.layers * self.recurrent_layer
    }

    fn tape_slot(&self) -> usize {
        self.layers * self.tape_layer
    }
}

/// One lane's part of a step.
#[derive(Clone, Debug)]
pub struct GdnLaneStep {
    /// The cell the step reads and the one it writes.
    pub current: Buffer,
    pub next: Buffer,
    /// Tape slots, in bytes: the pending rows' and the step's own.
    pub pending_slot: usize,
    pub step_slot: usize,
    /// The pending slot's rows to fold in, a bit each.
    pub pending_path: u32,
}

/// A step of some lanes, which every GDN layer of its graph takes part in.
#[derive(Clone, Debug)]
pub struct GdnStep {
    pub layout: GdnLayout,
    pub tape: Buffer,
    pub block: Block,
    pub lanes: Vec<GdnLaneStep>,
}

#[derive(Debug)]
struct Lane {
    cells: [Buffer; 2],
    /// Which cell and tape slot the next step reads; it writes the others.
    turn: usize,
    pending_path: u32,
    /// Rows of the last step, until some are accepted.
    stepped: u32,
}

/// The states of a number of lanes, all zero at first.
#[derive(Debug)]
pub struct GdnStates {
    layout: GdnLayout,
    /// Two slots a lane.
    tape: Buffer,
    lanes: Vec<Lane>,
}

impl GdnStates {
    pub fn new(device: &Device, dims: &Dimensions, lanes: usize) -> Result<Self> {
        let layout = GdnLayout::new(dims);
        // Shared storage starts zeroed.
        let cell = || device.buffer(layout.cell(), Storage::Shared);
        let lane = || -> Result<Lane> {
            Ok(Lane {
                cells: [cell()?, cell()?],
                turn: 0,
                pending_path: 0,
                stepped: 0,
            })
        };
        Ok(Self {
            layout,
            tape: device.buffer(2 * lanes * layout.tape_slot(), Storage::Private)?,
            lanes: (0..lanes).map(|_| lane()).collect::<Result<_>>()?,
        })
    }

    /// The next step of `lanes`, whose rows are the block's in turn. Until
    /// [`Self::accept`], another step of a lane replaces this one.
    pub fn step(&mut self, lanes: &[usize], block: Block) -> Result<GdnStep> {
        let distinct = (1..lanes.len()).all(|i| !lanes[..i].contains(&lanes[i]));
        let known = lanes.iter().all(|&l| l < self.lanes.len());
        if !distinct || !known || lanes.len() != block.lanes().len() {
            return Err(ModelError::Unsupported(format!(
                "a step of lanes {lanes:?}"
            )));
        }
        let mut steps = Vec::with_capacity(lanes.len());
        for (&index, rows) in lanes.iter().zip(block.lanes()) {
            let lane = &mut self.lanes[index];
            lane.stepped = rows.rows;
            let slot = |turn: usize| (2 * index + turn) * self.layout.tape_slot();
            steps.push(GdnLaneStep {
                current: lane.cells[lane.turn].clone(),
                next: lane.cells[1 - lane.turn].clone(),
                pending_slot: slot(lane.turn),
                step_slot: slot(1 - lane.turn),
                pending_path: lane.pending_path,
            });
        }
        Ok(GdnStep {
            layout: self.layout,
            tape: self.tape.clone(),
            block,
            lanes: steps,
        })
    }

    /// Keeps rows of the lane's last step, a bit each: a path from its first
    /// row on.
    pub fn accept(&mut self, lane: usize, path: u32) -> Result<()> {
        let refused = || ModelError::Unsupported(format!("path {path:#b} of lane {lane}"));
        let lane = self.lanes.get_mut(lane).ok_or_else(refused)?;
        if path & 1 == 0 || path >> lane.stepped != 0 {
            return Err(refused());
        }
        lane.pending_path = path;
        lane.turn = 1 - lane.turn;
        lane.stepped = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::dimensions::QWEN4_35B;

    #[test]
    fn a_cell_holds_every_gdn_layer() {
        let layout = GdnLayout::new(&QWEN4_35B);
        assert_eq!(layout.layers, 30);
        assert_eq!(layout.convolution_layer, 3 * 8192 * 2);
        assert_eq!(layout.recurrent_layer, 32 * 128 * 128 * 4);
        assert_eq!(
            layout.tape_layer,
            16 * (8192 * 2 + 6144 * 2 + 32 * 4 + 32 * 2)
        );
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn a_lane_turns_only_when_rows_are_accepted() {
        let device = Device::new().unwrap();
        let mut states = GdnStates::new(&device, &QWEN4_35B, 2).unwrap();
        let step = |states: &mut GdnStates| {
            let block = Block::chains(&device, &[3]).unwrap();
            states.step(&[1], block).unwrap().lanes.remove(0)
        };
        let first = step(&mut states);
        let again = step(&mut states);
        assert_eq!(first.step_slot, again.step_slot);
        assert!(first.next.same_allocation(&again.next));

        assert!(states.accept(1, 0b110).is_err(), "without the first row");
        assert!(states.accept(1, 0b1001).is_err(), "a row past the step's");
        states.accept(1, 0b11).unwrap();
        assert!(states.accept(1, 0b1).is_err(), "nothing stepped since");
        let after = step(&mut states);
        assert_eq!(after.pending_path, 0b11);
        assert_eq!(after.pending_slot, first.step_slot);
        assert_eq!(after.step_slot, first.pending_slot);
        assert!(after.current.same_allocation(&first.next));
        assert!(after.next.same_allocation(&first.current));
    }
}
