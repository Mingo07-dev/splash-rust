//! The keys and values of the attention layers, and their indexer's keys: in
//! 8-bit floats (E4M3), each 128 of a row with a scale of their own.
//!
//! A step writes its rows in the slots after the sequence's tokens before it
//! attends. The next step overwrites those the sequence does not accept.

use std::sync::Arc;

use splash_metal::{Buffer, Device, Storage};

use super::Dimensions;
use super::dimensions::Mixer;
use crate::{ModelError, Result};

/// The most tokens a sequence may hold. Past 131,072 the best tokens part from
/// the engine's in more rows than the bar of `nemo_teacher` allows.
pub const MOST_TOKENS: u32 = 1 << 19;

/// Dimensions that share a scale.
const SCALED: u32 = 128;
/// Alignment of each part of a layer's memory.
const SECTION: usize = 16 * 1024;

/// An attention layer's rows by position.
#[derive(Clone, Debug)]
pub struct KvLayer {
    pub keys: Buffer,
    pub key_scales: Buffer,
    pub values: Buffer,
    pub value_scales: Buffer,
    pub index: Buffer,
    pub index_scales: Buffer,
}

impl KvLayer {
    fn new(device: &Device, dims: &Dimensions, tokens: u32) -> Result<Self> {
        let [head, index] = [dims.head, dims.indexer_head];
        let widths = [
            head,
            head / SCALED,
            head,
            head / SCALED,
            index,
            index / SCALED,
        ];
        let bytes = widths.map(|w| (tokens as usize * w as usize).next_multiple_of(SECTION));
        // Shared storage takes no memory until it is written.
        let whole = device.buffer(bytes.iter().sum(), Storage::Shared)?;
        let mut at = 0;
        let mut part = |bytes: usize| {
            let part = whole.view(at, bytes);
            at += bytes;
            part
        };
        Ok(Self {
            keys: part(bytes[0])?,
            key_scales: part(bytes[1])?,
            values: part(bytes[2])?,
            value_scales: part(bytes[3])?,
            index: part(bytes[4])?,
            index_scales: part(bytes[5])?,
        })
    }
}

/// A step's rows, which every attention layer of its graph takes part in.
#[derive(Clone, Debug)]
pub struct KvStep {
    pub layers: Arc<[KvLayer]>,
    /// The position of the first row.
    pub first: u32,
    pub rows: u32,
}

impl KvStep {
    /// Tokens with the step's rows.
    pub fn tokens(&self) -> u32 {
        self.first + self.rows
    }
}

/// The attention state of one sequence, empty at first.
#[derive(Debug)]
pub struct KvState {
    layers: Arc<[KvLayer]>,
    capacity: u32,
    committed: u32,
    /// Rows of the last step, until some are accepted.
    stepped: u32,
}

impl KvState {
    /// For a sequence of up to `tokens` tokens.
    pub fn new(device: &Device, dims: &Dimensions, tokens: u32) -> Result<Self> {
        let kinds = dims.layer_kinds();
        let layers = kinds.iter().filter(|k| k.mixer == Mixer::SparseAttention);
        Ok(Self {
            layers: layers
                .map(|_| KvLayer::new(device, dims, tokens))
                .collect::<Result<_>>()?,
            capacity: tokens,
            committed: 0,
            stepped: 0,
        })
    }

    pub fn layers(&self) -> &[KvLayer] {
        &self.layers
    }

    /// Tokens the sequence has accepted.
    pub fn committed(&self) -> u32 {
        self.committed
    }

    /// The next `rows` rows, which take the place of those not accepted.
    pub fn step(&mut self, rows: u32) -> Result<KvStep> {
        if rows > self.capacity - self.committed {
            return Err(ModelError::Unsupported(format!(
                "{rows} rows after {} tokens, of at most {}",
                self.committed, self.capacity
            )));
        }
        self.stepped = rows;
        Ok(KvStep {
            layers: self.layers.clone(),
            first: self.committed,
            rows,
        })
    }

    /// Goes on from after the first `rows` rows of the last step.
    pub fn accept(&mut self, rows: u32) -> Result<()> {
        if rows > self.stepped {
            return Err(ModelError::Unsupported(format!(
                "{rows} of a step's {} rows accepted",
                self.stepped
            )));
        }
        self.committed += rows;
        self.stepped = 0;
        Ok(())
    }

    /// Goes back to the first `tokens` tokens, all accepted before.
    pub fn rewind(&mut self, tokens: u32) {
        self.committed = self.committed.min(tokens);
        self.stepped = 0;
    }
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests {
    use super::*;
    use crate::nemochonk::dimensions::NEMO_95B;

    #[test]
    fn a_state_goes_on_after_the_rows_it_accepts() {
        let device = Device::new().unwrap();
        let mut state = KvState::new(&device, &NEMO_95B, 100).unwrap();
        let step = state.step(8).unwrap();
        assert_eq!((step.layers.len(), step.first, step.tokens()), (8, 0, 8));
        assert!(state.accept(9).is_err());
        state.accept(3).unwrap();
        assert!(state.accept(1).is_err(), "a step is accepted once");
        assert_eq!(state.step(97).unwrap().first, 3);
        assert!(state.step(98).is_err());
        state.rewind(2);
        assert_eq!(state.committed(), 2);
    }
}
