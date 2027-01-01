//! Errors produced while reading GGUF bytes.

use crate::tensor_type::TensorType;

/// Every failure the GGUF parser can report.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum GgufError {
    /// The buffer ended before the requested bytes were available.
    #[error("truncated at byte {offset}: need {needed} more bytes")]
    Truncated {
        /// Offset of the read that did not fit.
        offset: usize,
        /// How many bytes were still missing.
        needed: u64,
    },
    /// The buffer does not start with the `GGUF` magic.
    #[error("bad magic: expected b\"GGUF\", got {0:?}")]
    BadMagic([u8; 4]),
    /// The file uses a GGUF version other than 2 or 3.
    #[error("unsupported GGUF version: {0}")]
    UnsupportedVersion(u32),
    /// A value or element type id has no GGUF meaning.
    #[error("invalid value type {value_type} at offset {offset}")]
    InvalidValueType {
        /// Offset of the type id.
        offset: usize,
        /// The unknown type id.
        value_type: u32,
    },
    /// A boolean value is neither 0 nor 1.
    #[error("invalid boolean {value} at offset {offset}")]
    InvalidBool {
        /// Offset of the boolean byte.
        offset: usize,
        /// The byte that was not 0 or 1.
        value: u8,
    },
    /// A GGUF string is not valid UTF-8.
    #[error("invalid UTF-8 at offset {offset}")]
    InvalidUtf8 {
        /// Offset of the string bytes.
        offset: usize,
    },
    /// An array is nested deeper than the supported maximum.
    #[error("array nested too deeply at offset {offset}")]
    ArrayTooDeep {
        /// Offset where the too-deep array starts.
        offset: usize,
    },
    /// The same metadata key appears more than once.
    #[error("duplicate metadata key: {0}")]
    DuplicateKey(String),
    /// `general.alignment` is not a non-zero power of two.
    #[error("invalid alignment: {0}")]
    BadAlignment(u64),
    /// A metadata entry does not hold the requested type.
    #[error("metadata key {key} is not of type {expected}")]
    WrongType {
        /// Key that was read.
        key: String,
        /// Type the caller asked for.
        expected: &'static str,
    },
    /// A tensor declares a ggml type id with no GGUF meaning.
    #[error("tensor {name}: unknown type id {type_id}")]
    UnknownTensorType {
        /// Name of the tensor that was read.
        name: String,
        /// The unknown type id.
        type_id: u32,
    },
    /// A tensor declares no dimension, or more than the supported maximum.
    #[error("tensor {name}: invalid number of dimensions: {n_dims}")]
    TooManyDims {
        /// Name of the tensor that was read.
        name: String,
        /// Number of dimensions read from the file.
        n_dims: u32,
    },
    /// A tensor shape or element count does not fit its type.
    #[error("tensor {name}: invalid shape for its type")]
    BadShape {
        /// Name of the tensor that was read.
        name: String,
    },
    /// The same tensor name appears more than once.
    #[error("duplicate tensor: {0}")]
    DuplicateTensor(String),
    /// A tensor offset is not a multiple of the file alignment.
    #[error("tensor {name}: offset {offset} is not aligned to {alignment}")]
    MisalignedTensor {
        /// Name of the tensor that was read.
        name: String,
        /// Offset that is not aligned.
        offset: u64,
        /// Alignment the offset had to respect.
        alignment: u64,
    },
    /// A tensor's data does not fit in a file of `file_len` bytes.
    #[error("tensor {name}: data does not fit in a file of {file_len} bytes")]
    TensorOutOfBounds {
        /// Name of the tensor that was read.
        name: String,
        /// Length of the file the tensor was checked against.
        file_len: u64,
    },
    /// Two tensors share at least one byte.
    #[error("tensors {first} and {second} overlap")]
    TensorOverlap {
        /// Name of the tensor that starts first.
        first: String,
        /// Name of the tensor starting inside the previous one.
        second: String,
    },
    /// The parts of a split file do not make one whole.
    #[error("split GGUF: {0}")]
    Split(String),
    /// An I/O error; `std::io::Error` is not comparable, so its text is kept.
    #[error("I/O error: {0}")]
    Io(String),
    /// A tensor type with no CPU dequantisation.
    #[error("no CPU dequantisation for type {}", .0.name())]
    UnsupportedDequant(TensorType),
    /// A byte buffer that is not a whole number of blocks.
    #[error("{len} bytes are not a whole number of {} blocks", .dtype.name())]
    DequantLength {
        /// Tensor type the bytes were read as.
        dtype: TensorType,
        /// Number of bytes given.
        len: usize,
    },
    /// An output buffer that does not hold exactly one f32 per element.
    #[error("output holds {actual} values, expected {expected}")]
    DequantOutputLength {
        /// Number of values the input decodes to.
        expected: usize,
        /// Length of the output buffer.
        actual: usize,
    },
}

/// Result of a GGUF parsing operation.
pub type Result<T> = std::result::Result<T, GgufError>;
