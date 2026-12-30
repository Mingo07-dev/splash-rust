//! Metal host layer: device, kernel library and pipelines, buffers, and command graphs
//! submitted in bounded command buffers, built on `objc2-metal`.
//!
//! Follows the shape of paperniuk/splash 1.8.2-m1's `runtime/metal/MetalBackend` (default
//! serial compute encoder, hazard-tracked buffers, buffers bound at `0..n` and the
//! parameter struct at `n`, pipelines specialised by `uint` function constants).

mod buffer;
mod device;
mod error;
mod gpu_cores;
mod graph;
mod profile;
mod residency;
mod submit;

pub use buffer::{Buffer, Plain, Storage};
pub use device::{BUILT_METALLIB, Capabilities, Device};
pub use error::{MetalError, Result};
pub use graph::{CommandGraph, Dispatch, Grid, PipelineKey, Size3, values_bytes};
pub use submit::{CommandReport, Running, SubmitOptions};
