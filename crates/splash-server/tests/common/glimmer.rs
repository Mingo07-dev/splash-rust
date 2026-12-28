//! What a chat needs of Muse Glimmer's own file.

use std::path::PathBuf;

use splash_tokenizer::{ChatTemplate, Tokenizer};

/// The tokenizer and chat template of the GGUF file named by
/// `SPLASH_RUST_GLIMMER_GGUF`.
pub fn model() -> (Tokenizer, ChatTemplate) {
    let path = std::env::var_os("SPLASH_RUST_GLIMMER_GGUF")
        .unwrap_or_else(|| panic!("SPLASH_RUST_GLIMMER_GGUF must point to its GGUF file"));
    let file = splash_gguf::GgufFile::open(PathBuf::from(path)).expect("the GGUF file must open");
    let metadata = &file.header().metadata;
    (
        Tokenizer::from_metadata(metadata).expect("the metadata must build a tokenizer"),
        ChatTemplate::from_metadata(metadata).expect("the template must compile"),
    )
}
