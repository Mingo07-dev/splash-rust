//! Errors raised while building a tokenizer from GGUF metadata.

/// Errors raised while building a [`Tokenizer`](crate::Tokenizer).
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum TokenizerError {
    /// A required metadata key is absent.
    #[error("missing metadata key: {0}")]
    MissingKey(&'static str),
    /// A metadata key is present with the wrong value type.
    #[error("metadata key {0} has the wrong type")]
    WrongType(&'static str),
    /// A metadata value has the right type but an unsupported value.
    #[error("{key}: unsupported value {value:?}")]
    Unsupported {
        /// Metadata key carrying the unsupported value.
        key: &'static str,
        /// Value found in the metadata.
        value: String,
    },
    /// The vocabulary is malformed.
    #[error("invalid vocabulary: {0}")]
    InvalidVocab(String),
    /// A merge line is malformed or its merged token is missing.
    #[error("invalid merge at line {index}: {merge:?}")]
    InvalidMerge {
        /// Line of the merge in `tokenizer.ggml.merges`.
        index: usize,
        /// Raw merge line, `"<a> <b>"`.
        merge: String,
    },
    /// A special token id is out of range or not a control token.
    #[error("{key}: invalid special token id {id}")]
    InvalidSpecial {
        /// Metadata key the id was read from.
        key: &'static str,
        /// Id found in the metadata.
        id: u64,
    },
    /// The pre-tokenizer regex failed to compile or match.
    #[error("regex error: {0}")]
    Regex(String),
}
