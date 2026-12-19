//! Errors produced while reading GGUF bytes.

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
}

/// Result of a GGUF parsing operation.
pub type Result<T> = std::result::Result<T, GgufError>;
