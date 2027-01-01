//! The tower of NemoChonk Nano, which is Pixtral's: a ViT with no biases, whose
//! patches all see each other. A learned row stands between the picture's rows
//! in the prompt.
//!
//! Its formulas are those of Mistral's model and of llama.cpp's reading of this
//! file (tools/mtmd at e805ea6e); no code is taken from either.

pub mod dimensions;
pub mod reference;
mod tower;
pub mod weights;

pub use dimensions::{Dimensions, PROJECTOR_TYPE};
pub(super) use tower::NemoChonk;
pub use tower::turns;
