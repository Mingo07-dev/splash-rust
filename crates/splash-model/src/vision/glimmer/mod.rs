//! The tower of Muse Glimmer 1.5: a ViT that attends in windows.

pub mod dimensions;
pub mod reference;
mod tower;
pub mod weights;

pub use dimensions::{Dimensions, PROJECTOR_TYPE};
pub(super) use tower::Glimmer;
