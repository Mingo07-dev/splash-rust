//! The DFlash2 draft: a small model that proposes the tokens after the last one
//! from the target's hidden states.

mod chain;
pub mod dimensions;
mod model;
pub(crate) mod vocabulary;
pub mod weights;

pub use chain::{Guess, drawn_chain, greedy_guesses};
pub use dimensions::DraftDimensions;
pub use model::{Draft, DraftCheckpoint, DraftContext, DraftScratch};
pub use vocabulary::DraftHead;
