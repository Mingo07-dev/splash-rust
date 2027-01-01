//! The vision towers, which a projector file (a GGUF of the architecture
//! `clip`) holds apart from the text model: ViTs whose rows stand for a picture
//! in the text model's prompt.

pub mod glimmer;
mod grid;
mod metadata;
pub mod nemochonk;
pub mod qwen4;
pub mod reference;
mod tower;
pub mod weights;

pub use grid::{PatchGrid, Window};
pub use tower::VisionTower;

/// The colours of a pixel.
pub const CHANNELS: u32 = 3;
