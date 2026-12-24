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

/// The next rows of one lane's prompt, folded into its state at once: every
/// GDN layer of the graph reads `current` and writes `next`.
#[derive(Clone, Debug)]
pub struct GdnPrefill {
    pub layout: GdnLayout,
    pub rows: u32,
    pub current: Buffer,
    pub next: Buffer,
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

impl Lane {
    /// A pending path is applied by the next decode step only.
    fn takes_prompt(&self) -> bool {
        self.pending_path == 0
    }

    /// Goes on from the first cell. The other one and the tape are written
    /// before they are read.
    fn begin(&mut self) {
        self.turn = 0;
        self.pending_path = 0;
        self.stepped = 0;
    }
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

    /// Empties the lanes. No step may be running.
    pub fn reset(&mut self) -> Result<()> {
        for lane in &mut self.lanes {
            lane.cells[0].clear()?;
            lane.begin();
        }
        Ok(())
    }

    /// A copy of the lane's state, for [`Self::restore`]: not after a decode
    /// step, nor while a step is running.
    pub fn checkpoint(&self, lane: usize) -> Result<Vec<u8>> {
        let lane = &self.lanes[lane];
        if !lane.takes_prompt() {
            let after = "a checkpoint after a decode step";
            return Err(ModelError::Unsupported(after.into()));
        }
        Ok(lane.cells[lane.turn].read()?)
    }

    /// Goes back to a [`Self::checkpoint`]. No step may be running.
    pub fn restore(&mut self, lane: usize, cell: &[u8]) -> Result<()> {
        let lane = &mut self.lanes[lane];
        lane.cells[0].write(cell)?;
        lane.begin();
        Ok(())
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

    /// The next `rows` rows of a lane's prompt. The lane must have no accepted
    /// rows of a [`Self::step`]: only a later step folds those in.
    pub fn prefill(&mut self, lane: usize, rows: u32) -> Result<GdnPrefill> {
        let refused = || ModelError::Unsupported(format!("a prompt of {rows} rows in lane {lane}"));
        let lane = self.lanes.get_mut(lane).ok_or_else(refused)?;
        if rows == 0 || !lane.takes_prompt() {
            return Err(refused());
        }
        // The cell a step wrote is written over.
        lane.stepped = 0;
        Ok(GdnPrefill {
            layout: self.layout,
            rows,
            current: lane.cells[lane.turn].clone(),
            next: lane.cells[1 - lane.turn].clone(),
        })
    }

    /// Whether the lane takes a [`Self::prefill`]: not after a decode step.
    pub fn takes_prompt(&self, lane: usize) -> bool {
        self.lanes[lane].takes_prompt()
    }

    /// Goes on from what the lane's last [`Self::prefill`] wrote.
    pub fn keep_prefill(&mut self, lane: usize) {
        let lane = &mut self.lanes[lane];
        lane.turn = 1 - lane.turn;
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

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn a_prompt_leaves_nothing_pending_and_goes_before_the_steps() {
        let device = Device::new().unwrap();
        let mut states = GdnStates::new(&device, &QWEN4_35B, 1).unwrap();
        let first = states.prefill(0, 40).unwrap();
        states.keep_prefill(0);
        let second = states.prefill(0, 7).unwrap();
        assert!(second.current.same_allocation(&first.next));
        assert!(second.next.same_allocation(&first.current));
        states.keep_prefill(0);

        let block = Block::chains(&device, &[1]).unwrap();
        let step = states.step(&[0], block).unwrap().lanes.remove(0);
        assert_eq!(step.pending_path, 0);
        assert!(step.current.same_allocation(&second.next));
        states.accept(0, 1).unwrap();
        assert!(states.prefill(0, 1).is_err(), "a row is still pending");
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn a_reset_lane_starts_from_zeros_again() {
        let device = Device::new().unwrap();
        let mut states = GdnStates::new(&device, &QWEN4_35B, 1).unwrap();
        let step = |states: &mut GdnStates| {
            let block = Block::chains(&device, &[2]).unwrap();
            states.step(&[0], block).unwrap().lanes.remove(0)
        };
        // Whichever cell the lane was to read, and with rows pending or not.
        for accepted in 0..3 {
            for _ in 0..accepted {
                let of_lane = step(&mut states);
                of_lane.current.write(&[1u8; 8]).unwrap();
                of_lane.next.write(&[1u8; 8]).unwrap();
                states.accept(0, 0b11).unwrap();
            }
            step(&mut states);
            states.reset().unwrap();
            assert!(states.takes_prompt(0));
            assert!(states.accept(0, 1).is_err(), "nothing stepped since");
            let first = states.prefill(0, 1).unwrap();
            let zeros = |cell: &Buffer| cell.read::<u8>().unwrap().iter().all(|&b| b == 0);
            assert!(zeros(&first.current), "after {accepted} steps");
        }
    }
}
