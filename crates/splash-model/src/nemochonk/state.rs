//! What the GDP layers carry from step to step.
//!
//! A step reads the state in one cell and writes it, its rows folded in, to
//! the other; the sequence goes on from there once it accepts the rows. A
//! decode step's rows are kept, so that the first of them alone can be folded
//! in again if the others are not accepted.

use splash_metal::{Buffer, CommandGraph, Device, Storage};

use super::Dimensions;
use super::dimensions::Mixer;
use super::weights::{GdpWeights, outputs};
use crate::ops::{GDP_DECODE_ROWS, gdp_decode};
use crate::selection::LANE_ROWS;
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
    kept: Option<KeptRows>,
}

impl GdpStep {
    /// Where the `index`-th layer's projections go, for [`GdpState::accept`]:
    /// anywhere if it is `None`, as the step is a prompt's or a single row.
    pub fn kept(&self, index: usize) -> Result<Option<[Buffer; 2]>> {
        let kept = self.kept.as_ref();
        kept.map(|kept| kept.layer(index)).transpose()
    }
}

/// The projections of a decode step's rows, bf16, a layer after the other, and
/// then room for outputs that nothing reads.
#[derive(Clone, Debug)]
struct KeptRows {
    rows: Buffer,
    /// Bytes of a layer's qkvg, and of its beta and alpha.
    widths: [usize; 2],
    unread: Buffer,
}

impl KeptRows {
    fn new(device: &Device, dims: &Dimensions, layers: &[GdpWeights]) -> Result<Self> {
        let bytes =
            |columns: u32| (LANE_ROWS.max(GDP_DECODE_ROWS) * columns) as usize * size_of::<u16>();
        let widest = |of: fn(&GdpWeights) -> u32| layers.iter().map(of).max().unwrap_or(1);
        let widths = [widest(|w| outputs(&w.qkvg)), widest(|w| w.beta_alpha.rows)].map(bytes);
        let room = |bytes| device.buffer(bytes, Storage::Private);
        Ok(Self {
            rows: room(layers.len().max(1) * (widths[0] + widths[1]))?,
            widths,
            unread: room(bytes(dims.gdp_width()))?,
        })
    }

    fn layer(&self, index: usize) -> Result<[Buffer; 2]> {
        let [qkvg, beta_alpha] = self.widths;
        let at = index * (qkvg + beta_alpha);
        Ok([
            self.rows.view(at, qkvg)?,
            self.rows.view(at + qkvg, beta_alpha)?,
        ])
    }
}

/// The state of one sequence, zero at first.
#[derive(Debug)]
pub struct GdpState {
    dims: Dimensions,
    /// Of each layer, to fold rows in again.
    weights: Vec<GdpWeights>,
    layout: GdpLayout,
    kept: KeptRows,
    cells: [Buffer; 2],
    /// Which cell the next step reads.
    turn: usize,
    /// Rows of the last step, until they are accepted.
    stepped: u32,
}

impl GdpState {
    /// For the GDP layers of these `weights`, in their order.
    pub fn new(device: &Device, dims: &Dimensions, weights: Vec<GdpWeights>) -> Result<Self> {
        let layout = GdpLayout::new(dims);
        // Shared storage starts zeroed.
        let cell = || device.buffer(layout.cell(), Storage::Shared);
        Ok(Self {
            dims: dims.clone(),
            layout,
            kept: KeptRows::new(device, dims, &weights)?,
            weights,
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
            kept: (2..=GDP_DECODE_ROWS)
                .contains(&rows)
                .then(|| self.kept.clone()),
        }
    }

    /// Goes on from after the first `rows` rows of the last step. If they are
    /// some of a decode step's, `graph` folds them in: it must run
    /// before the next step reads the state.
    pub fn accept(&mut self, graph: &mut CommandGraph, rows: u32) -> Result<()> {
        let stepped = std::mem::take(&mut self.stepped);
        if rows == 0 {
            return Ok(());
        }
        if rows < stepped && stepped <= GDP_DECODE_ROWS {
            let step = self.step(rows);
            self.stepped = 0;
            for (index, weights) in self.weights.iter().enumerate() {
                let [qkvg, beta_alpha] = self.kept.layer(index)?;
                let rows = [&qkvg, &beta_alpha];
                let output = &self.kept.unread;
                gdp_decode(graph, &self.dims, weights, index, &step, rows, output)?;
            }
        } else if rows != stepped {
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

    /// Goes on from what [`Self::current`] once held.
    pub fn restore(&mut self, cell: &[u8]) -> Result<()> {
        self.stepped = 0;
        self.current().write(cell)?;
        Ok(())
    }

    /// Goes on from no rows at all.
    pub fn reset(&mut self) -> Result<()> {
        self.restore(&vec![0; self.layout.cell()])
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
        let mut state = GdpState::new(&device, &NEMO_95B, Vec::new()).unwrap();
        let first = state.step(1);
        first.next.view(0, 4).unwrap().write(&[7u32]).unwrap();
        let accept = |state: &mut GdpState, rows| state.accept(&mut CommandGraph::new(), rows);
        accept(&mut state, 0).unwrap();
        let read = |buffer: &Buffer| buffer.view(0, 4).unwrap().read::<u32>().unwrap()[0];
        assert_eq!(read(&state.step(9).current), 0);
        assert!(accept(&mut state, 1).is_err(), "a part of a prompt's step");
        state.step(2);
        assert!(accept(&mut state, 3).is_err());
        state.step(1);
        accept(&mut state, 1).unwrap();
        assert_eq!(read(state.current()), 7);
        state.reset().unwrap();
        assert_eq!(read(state.current()), 0);
    }
}
