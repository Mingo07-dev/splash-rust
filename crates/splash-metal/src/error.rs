//! Errors of the Metal host layer.

use std::time::Duration;

/// A failure of the Metal host layer.
#[derive(Debug, thiserror::Error)]
pub enum MetalError {
    #[error("no Metal device available")]
    NoDevice,
    #[error("cannot create a Metal command queue")]
    NoCommandQueue,
    #[error("cannot keep the buffers resident: {0}")]
    Residency(String),
    #[error("cannot load metallib {path}: {message}")]
    LibraryLoad { path: String, message: String },
    #[error("kernel function {name:?} not found or not specialisable: {message}")]
    Function { name: String, message: String },
    #[error("cannot build the pipeline for {name:?}: {message}")]
    Pipeline { name: String, message: String },
    /// The driver refused a buffer; callers may free memory and retry.
    #[error("Metal refused a buffer of {bytes} bytes")]
    Allocation { bytes: usize },
    #[error("view [{offset}, {offset}+{length}) is outside its {available}-byte buffer")]
    ViewOutOfRange {
        offset: usize,
        length: usize,
        available: usize,
    },
    #[error("buffer is private: the CPU cannot read or write it")]
    PrivateBuffer,
    #[error("length {length} bytes is not a whole number of {element}-byte elements")]
    ElementMismatch { length: usize, element: usize },
    #[error("dispatch {index} of {name:?}: {message}")]
    InvalidDispatch {
        index: usize,
        name: String,
        message: String,
    },
    #[error("cannot create a Metal command buffer or encoder")]
    Encoding,
    #[error("GPU command failed: {0}")]
    Command(String),
    /// The command made no progress within the watchdog timeout.
    #[error("GPU command did not complete within {0:?}")]
    Timeout(Duration),
}

/// Result alias of this crate.
pub type Result<T> = std::result::Result<T, MetalError>;
