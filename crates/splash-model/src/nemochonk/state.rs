//! What the GDP layers carry from step to step.
//!
//! A step reads the state in one cell and writes it, its rows folded in, to
//! the other; the sequence goes on from there once it accepts the rows.

use splash_metal::{Buffer, Device, Storage};

use super::Dimensions;
use super::dimensions::Mixer;
use crate::{ModelError, Result};

/// Alignment of a layer's part of a cell.
const SECTION: usize = 16 * 1024;

/// Where the GDP layers' parts of a cell are, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdpLayout {
    pub layers: usize,
    /// A layer's last convolution inputs, fp32; every layer's come first.
    pub convolution_layer: usize,
    /// A layer's memory, fp32.
    pub memory_layer: usize,
}

impl GdpLayout {
    pub fn new(dims: &Dimensions) -> Self {
        let kinds = dims.layer_kinds();
        let floats = |count: u32| count as usize * size_of::<f32>();
        Self {
            layers: kinds.iter().filter(|k| k.mixer == Mixer::Gdp).count(),
            convolution_layer: floats((dims.conv_taps - 1) * dims.gdp_mixed())
                .next_multiple_of(SECTION),
            memory_layer: floats(dims.gdp_width() * dims.gdp_key).next_multiple_of(SECTION),
        }
    }

    fn cell(&self) -> usize {
        self.layers * (self.convolution_layer + self.memory_layer)
    }

    /// The convolution inputs and the memory of the `index`-th GDP layer in
    /// `cell`.
    pub fn parts(&self, cell: &Buffer, index: usize) -> Result<[Buffer; 2]> {
        let memories = self.layers * self.convolution_layer;
        Ok([
            cell.view(index * self.convolution_layer, self.convolution_layer)?,
            cell.view(memories + index * self.memory_layer, self.memory_layer)?,
        ])
    }
}

/// A step's rows, which every GDP layer of its graph takes part in.
#[derive(Clone, Debug)]
pub struct GdpStep {
    pub layout: GdpLayout,
    pub rows: u32,
    pub current: Buffer,
    pub next: Buffer,
}

/// The state of one sequence, zero at first.
#[derive(Debug)]
pub struct GdpState {
    layout: GdpLayout,
    cells: [Buffer; 2],
    /// Which cell the next step reads.
    turn: usize,
    /// Rows of the last step, until they are accepted.
    stepped: u32,
}

impl GdpState {
    pub fn new(device: &Device, dims: &Dimensions) -> Result<Self> {
        let layout = GdpLayout::new(dims);
        // Shared storage starts zeroed.
        let cell = || device.buffer(layout.cell(), Storage::Shared);
        Ok(Self {
            layout,
            cells: [cell()?, cell()?],
            turn: 0,
            stepped: 0,
        })
    }

    /// The next `rows` rows, which take the place of those of a step that was
    /// not accepted.
    pub fn step(&mut self, rows: u32) -> GdpStep {
        self.stepped = rows;
        GdpStep {
            layout: self.layout,
            rows,
            current: self.cells[self.turn].clone(),
            next: self.cells[1 - self.turn].clone(),
        }
    }

    /// Goes on from after the last step's rows: all of them or none.
    pub fn accept(&mut self, rows: u32) -> Result<()> {
        let stepped = std::mem::take(&mut self.stepped);
        if rows == 0 {
            return Ok(());
        }
        if rows != stepped {
            return Err(ModelError::Unsupported(format!(
                "{rows} of a step's {stepped} rows accepted"
            )));
        }
        self.turn = 1 - self.turn;
        Ok(())
    }

    /// The cell the next step reads.
    pub fn current(&self) -> &Buffer {
        &self.cells[self.turn]
    }

    /// Goes on from no rows at all.
    pub fn reset(&mut self) -> Result<()> {
        self.stepped = 0;
        self.current().write(&vec![0u8; self.layout.cell()])?;
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests {
    use super::*;
    use crate::nemochonk::dimensions::NEMO_95B;

    #[test]
    fn a_layer_carries_three_rows_and_a_matrix_a_head() {
        let layout = GdpLayout::new(&NEMO_95B);
        assert_eq!(layout.layers, 32);
        assert_eq!(layout.convolution_layer, 13 * SECTION);
        assert_eq!(layout.memory_layer, 24 * 64 * 128 * 4);
    }

    #[test]
    fn accepted_rows_turn_the_cells_and_others_do_not() {
        let device = Device::new().unwrap();
        let mut state = GdpState::new(&device, &NEMO_95B).unwrap();
        let first = state.step(1);
        first.next.view(0, 4).unwrap().write(&[7u32]).unwrap();
        state.accept(0).unwrap();
        let read = |buffer: &Buffer| buffer.view(0, 4).unwrap().read::<u32>().unwrap()[0];
        assert_eq!(read(&state.step(2).current), 0);
        assert!(state.accept(1).is_err());
        state.step(1);
        state.accept(1).unwrap();
        assert_eq!(read(state.current()), 7);
        state.reset().unwrap();
        assert_eq!(read(state.current()), 0);
    }
}
