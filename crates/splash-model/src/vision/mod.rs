//! The vision tower of Muse Glimmer 1.5, which its projector file (a GGUF of
//! the architecture `clip`) holds apart from the text model: a ViT whose rows
//! stand for a picture in the text model's prompt.

pub mod dimensions;
mod grid;
pub mod reference;
mod tower;
pub mod weights;

pub use dimensions::Dimensions;
pub use grid::{PatchGrid, Window};
pub use tower::VisionTower;
