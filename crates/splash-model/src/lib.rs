//! The model graphs: weights, kernel dispatches and, as the port grows, layers
//! and state of each family.

pub mod affine;
mod blocks;
pub mod draft;
mod error;
pub mod float;
pub mod fractional;
pub mod glimmer;
mod metadata;
pub mod model_file;
pub mod nemochonk;
pub mod nvfp4;
pub mod ops;
pub mod planes;
pub mod quant;
pub mod qwen4;
pub mod reference;
pub mod safetensors;
pub mod sampling;
mod scratch;
pub mod selection;
pub mod target;
#[cfg(test)]
mod test_support;
pub mod vision;

pub use error::{ModelError, Result};
