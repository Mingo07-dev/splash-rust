//! What a chat needs of a model's own file.

use std::path::PathBuf;

use splash_tokenizer::{ChatTemplate, Tokenizer};

/// The tokenizer and chat template of the GGUF file that `variable` names.
pub fn model(variable: &str) -> (Tokenizer, ChatTemplate) {
    let path = std::env::var_os(variable)
        .unwrap_or_else(|| panic!("{variable} must point to a GGUF file"));
    let file = splash_gguf::GgufFile::open(PathBuf::from(path)).expect("the GGUF file must open");
    let metadata = &file.header().metadata;
    (
        Tokenizer::from_metadata(metadata).expect("the metadata must build a tokenizer"),
        ChatTemplate::from_metadata(metadata).expect("the template must compile"),
    )
}
