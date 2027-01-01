//! The tower of Qwen4-35B-A3B, which is Qwen3-VL's: a ViT whose patches all
//! see each other.

pub mod dimensions;
pub mod reference;
mod tower;
pub mod weights;

pub use dimensions::{Dimensions, PROJECTOR_TYPE};
pub(super) use tower::Qwen4;
