//! Errors of model loading and graph building.

use thiserror::Error;

pub type Result<T> = std::result::Result<T, ModelError>;

#[derive(Debug, Error)]
pub enum ModelError {
    #[error(transparent)]
    Gguf(#[from] splash_gguf::GgufError),
    #[error(transparent)]
    Metal(#[from] splash_metal::MetalError),
    #[error(transparent)]
    Tokenizer(#[from] splash_tokenizer::TokenizerError),
    #[error("safetensors: {0}")]
    Safetensors(String),
    #[error("metadata {key}: expected {expected}, found {found}")]
    Metadata {
        key: String,
        expected: String,
        found: String,
    },
    #[error("tensor {0} is missing")]
    MissingTensor(String),
    #[error("tensor {name}: expected {expected} elements, found {found}")]
    Shape {
        name: String,
        expected: String,
        found: String,
    },
    #[error("tensor {name}: type {dtype} cannot be loaded as {wanted}")]
    TensorType {
        name: String,
        dtype: &'static str,
        wanted: &'static str,
    },
    #[error("tensor {0} holds values bf16 cannot represent exactly")]
    InexactBf16(String),
    #[error("logits row {0} has no value to choose a token by")]
    NoToken(u32),
    #[error("{0}")]
    Unsupported(String),
}
