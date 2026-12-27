//! Byte-level BPE tokenizer built from GGUF metadata.
//!
//! The pipeline reproduces the HF `tokenizers` model that Splash derives
//! from a GGUF: added tokens are split out first, then each segment goes
//! through the pre-tokenizer the file names, byte-level encoding and BPE with
//! `ignore_merges`.

mod bpe;
mod byte_level;
mod chat_template;
mod error;
mod pretokenize;

pub use chat_template::{ChatTemplate, ChatTemplateError, RenderOptions};
pub use error::TokenizerError;
pub use pretokenize::PreTokenizer;

use std::collections::HashMap;

use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use fancy_regex::Regex;
use pretokenize::split_pieces;
use splash_gguf::{Metadata, Value};

use bpe::Bpe;
use byte_level::ByteLevel;

/// Token type of a normal vocabulary entry.
pub const TOKEN_TYPE_NORMAL: i32 = 1;
/// Token type of a control token, a.k.a. a special token.
pub const TOKEN_TYPE_CONTROL: i32 = 3;
/// Token type of a user-defined token.
pub const TOKEN_TYPE_USER_DEFINED: i32 = 4;
/// Token type of an unused vocabulary slot.
pub const TOKEN_TYPE_UNUSED: i32 = 5;

// Metadata keys read by [`Tokenizer::from_metadata`].
const KEY_MODEL: &str = "tokenizer.ggml.model";
const KEY_PRE: &str = "tokenizer.ggml.pre";
const KEY_TOKENS: &str = "tokenizer.ggml.tokens";
const KEY_TOKEN_TYPE: &str = "tokenizer.ggml.token_type";
const KEY_MERGES: &str = "tokenizer.ggml.merges";
const KEY_EOS_TOKEN_ID: &str = "tokenizer.ggml.eos_token_id";
const KEY_PAD_TOKEN_ID: &str = "tokenizer.ggml.padding_token_id";
const KEY_BOS_TOKEN_ID: &str = "tokenizer.ggml.bos_token_id";
const KEY_ADD_BOS_TOKEN: &str = "tokenizer.ggml.add_bos_token";
const KEY_ADD_EOS_TOKEN: &str = "tokenizer.ggml.add_eos_token";

/// The special tokens a model declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecialTokens {
    /// End of sequence.
    pub eos: u32,
    /// Padding, when the model declares it.
    pub pad: Option<u32>,
    /// Beginning of sequence, when the model declares it.
    pub bos: Option<u32>,
    /// Whether a raw text begins with `bos`; a chat template writes its own.
    pub adds_bos: bool,
}

/// A byte-level BPE tokenizer built from GGUF metadata.
#[derive(Debug)]
pub struct Tokenizer {
    tokens: Vec<String>,
    token_types: Vec<i32>,
    ids: HashMap<String, u32>,
    byte_ids: [u32; byte_level::ALPHABET],
    bpe: Bpe,
    added: AhoCorasick,
    added_ids: Vec<u32>,
    regex: Regex,
    bytes: ByteLevel,
    special: SpecialTokens,
}

impl Tokenizer {
    /// Builds a tokenizer from raw parts, validating them.
    pub fn new(
        pre: PreTokenizer,
        tokens: Vec<String>,
        token_types: Vec<i32>,
        merges: &[&str],
        special: SpecialTokens,
    ) -> Result<Tokenizer, TokenizerError> {
        let ids = build_ids(&tokens, &token_types)?;
        let bytes = ByteLevel::build();
        let byte_ids = build_byte_ids(&bytes, &ids)?;
        let bpe = Bpe::new(merges, &ids)?;
        check_special_ids(&special, &token_types)?;
        let (added, added_ids) = build_added(&tokens, &token_types)?;
        let regex =
            Regex::new(pre.pattern()).map_err(|error| TokenizerError::Regex(error.to_string()))?;
        Ok(Self {
            tokens,
            token_types,
            ids,
            byte_ids,
            bpe,
            added,
            added_ids,
            regex,
            bytes,
            special,
        })
    }

    /// Builds a tokenizer from GGUF metadata.
    pub fn from_metadata(md: &Metadata) -> Result<Tokenizer, TokenizerError> {
        require_str(KEY_MODEL, md, "gpt2")?;
        let pre = str_value(KEY_PRE, md)?;
        let pre = PreTokenizer::named(pre).ok_or_else(|| unsupported(KEY_PRE, pre))?;
        let tokens = string_array(KEY_TOKENS, md)?;
        let token_types = token_type_array(KEY_TOKEN_TYPE, md)?;
        let merges = str_array(KEY_MERGES, md)?;
        let special = SpecialTokens {
            eos: special_id(KEY_EOS_TOKEN_ID, md)?,
            pad: optional_special_id(KEY_PAD_TOKEN_ID, md)?,
            bos: optional_special_id(KEY_BOS_TOKEN_ID, md)?,
            adds_bos: flag(KEY_ADD_BOS_TOKEN, md)?,
        };
        if flag(KEY_ADD_EOS_TOKEN, md)? {
            return Err(unsupported(KEY_ADD_EOS_TOKEN, "true"));
        }
        Self::new(pre, tokens, token_types, &merges, special)
    }

    /// The bytes each token stands for, without building the rest.
    pub fn vocabulary_bytes(md: &Metadata) -> Result<Vec<Vec<u8>>, TokenizerError> {
        let bytes = ByteLevel::build();
        let tokens = str_array(KEY_TOKENS, md)?.into_iter();
        Ok(tokens.map(|token| bytes.decode(token)).collect())
    }

    /// Encodes `text` into token ids.
    ///
    /// When `parse_special` is true the text is first split at the added
    /// tokens, which become their ids directly; the text between them goes
    /// through the normal pipeline.
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if parse_special {
            self.encode_split(text, |part, out| self.encode_segment(part, out), &mut out);
        } else {
            self.encode_segment(text, &mut out);
        }
        out
    }

    /// As `encode(text, true)`, after the token the model begins a raw text
    /// with, if any and if the text does not spell it itself, as a rendered
    /// chat prompt does: the model was trained on one.
    pub fn encode_raw(&self, text: &str) -> Vec<u32> {
        let mut out = self.encode(text, true);
        let bos = self.special.bos.filter(|_| self.special.adds_bos);
        if let Some(bos) = bos.filter(|bos| out.first() != Some(bos)) {
            out.insert(0, bos);
        }
        out
    }

    /// As `encode(text, true)`, for a text that holds `mark` inside the added
    /// tokens it only spells: those are not found, and `mark` is taken out of
    /// the text between the others before it is encoded.
    pub fn encode_marked(&self, text: &str, mark: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let plain = |part: &str, out: &mut Vec<u32>| {
            self.encode_segment(&part.replace(mark, ""), out);
        };
        self.encode_split(text, plain, &mut out);
        out
    }

    /// The added tokens and their ids, in id order.
    pub fn added_tokens(&self) -> impl Iterator<Item = (&str, u32)> {
        self.added_ids
            .iter()
            .filter_map(|&id| Some((self.id_to_token(id)?, id)))
    }

    /// Splits `text` at the added tokens, which become their ids, and gives
    /// the text between them to `plain`.
    fn encode_split(&self, text: &str, plain: impl Fn(&str, &mut Vec<u32>), out: &mut Vec<u32>) {
        let mut cursor = 0usize;
        for found in self.added.find_iter(text) {
            if found.start() > cursor {
                plain(&text[cursor..found.start()], out);
            }
            out.push(self.added_ids[found.pattern().as_usize()]);
            cursor = found.end();
        }
        if cursor < text.len() {
            plain(&text[cursor..], out);
        }
    }

    /// Decodes token ids back to text.
    ///
    /// Ids out of range are ignored; when `skip_special` is true, ids of
    /// type [`TOKEN_TYPE_CONTROL`] are dropped.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if skip_special && self.is_special(id) {
                continue;
            }
            self.push_bytes(id, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// The bytes one token stands for, which may end inside a character;
    /// `None` for an id out of range.
    pub fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        let mut bytes = Vec::new();
        self.push_bytes(id, &mut bytes).then_some(bytes)
    }

    /// Appends a token's bytes; `false` for an id out of range.
    fn push_bytes(&self, id: u32, bytes: &mut Vec<u8>) -> bool {
        let Some(token) = self.id_to_token(id) else {
            return false;
        };
        bytes.extend(self.bytes.decode(token));
        true
    }

    /// Number of tokens in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Returns the id of `token`.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.ids.get(token).copied()
    }

    /// Returns the token stored at `id`.
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// Whether `id` is a control (special) token.
    pub fn is_special(&self, id: u32) -> bool {
        self.token_types.get(id as usize) == Some(&TOKEN_TYPE_CONTROL)
    }

    /// The end-of-sequence token id.
    pub fn eos_id(&self) -> u32 {
        self.special.eos
    }

    /// The padding token id, when the model declares one.
    pub fn pad_id(&self) -> Option<u32> {
        self.special.pad
    }

    /// The beginning-of-sequence token id, when the model declares one.
    pub fn bos_id(&self) -> Option<u32> {
        self.special.bos
    }

    /// Encodes one segment that holds no added token.
    fn encode_segment(&self, text: &str, out: &mut Vec<u32>) {
        for piece in split_pieces(&self.regex, text) {
            self.encode_piece(piece, out);
        }
    }

    /// Encodes one pre-tokenizer piece.
    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let mapped = self.bytes.encode(piece);
        if let Some(&id) = self.ids.get(mapped.as_str()) {
            out.push(id);
            return;
        }
        let symbols: Vec<u32> = piece
            .bytes()
            .map(|b| self.byte_ids[usize::from(b)])
            .collect();
        out.extend(self.bpe.merge(symbols));
    }
}

/// Validates the vocabulary and token types and builds the token -> id map.
///
/// Returns [`TokenizerError::InvalidVocab`] for an empty vocabulary, a
/// token-type count mismatch, an empty or duplicate token, or an unknown
/// token type.
fn build_ids(
    tokens: &[String],
    token_types: &[i32],
) -> Result<HashMap<String, u32>, TokenizerError> {
    if tokens.is_empty() {
        return Err(TokenizerError::InvalidVocab(
            "the vocabulary is empty".to_owned(),
        ));
    }
    if token_types.len() != tokens.len() {
        return Err(TokenizerError::InvalidVocab(format!(
            "{} tokens but {} token types",
            tokens.len(),
            token_types.len()
        )));
    }
    let mut ids: HashMap<String, u32> = HashMap::with_capacity(tokens.len());
    for (index, token) in tokens.iter().enumerate() {
        if token.is_empty() {
            return Err(TokenizerError::InvalidVocab(format!(
                "token {index} is empty"
            )));
        }
        let id = to_id(index)?;
        if ids.insert(token.clone(), id).is_some() {
            return Err(TokenizerError::InvalidVocab(format!(
                "duplicate token {token:?}"
            )));
        }
    }
    for (index, kind) in token_types.iter().enumerate() {
        if !matches!(
            *kind,
            TOKEN_TYPE_NORMAL | TOKEN_TYPE_CONTROL | TOKEN_TYPE_USER_DEFINED | TOKEN_TYPE_UNUSED
        ) {
            return Err(TokenizerError::InvalidVocab(format!(
                "token {index} has type {kind}"
            )));
        }
    }
    Ok(ids)
}

/// Builds the byte-level char to token id table.
///
/// Returns [`TokenizerError::InvalidVocab`] when a byte char is not a token.
fn build_byte_ids(
    bytes: &ByteLevel,
    ids: &HashMap<String, u32>,
) -> Result<[u32; byte_level::ALPHABET], TokenizerError> {
    let mut byte_ids = [0u32; byte_level::ALPHABET];
    for (byte, slot) in byte_ids.iter_mut().enumerate() {
        let token = bytes.char_of(byte).to_string();
        let Some(&id) = ids.get(token.as_str()) else {
            return Err(TokenizerError::InvalidVocab(format!(
                "byte char {byte} is not a token"
            )));
        };
        *slot = id;
    }
    Ok(byte_ids)
}

/// Checks that the declared special ids name control tokens.
///
/// Returns [`TokenizerError::InvalidSpecial`] for an id that is not a control
/// token.
fn check_special_ids(special: &SpecialTokens, token_types: &[i32]) -> Result<(), TokenizerError> {
    let declared = [
        (KEY_EOS_TOKEN_ID, Some(special.eos)),
        (KEY_PAD_TOKEN_ID, special.pad),
        (KEY_BOS_TOKEN_ID, special.bos),
    ];
    for (key, id) in declared {
        if let Some(id) = id {
            check_special(id, key, token_types)?;
        }
    }
    Ok(())
}

/// Collects control and user-defined tokens as added-token patterns and builds
/// the Aho-Corasick matcher over them.
///
/// Returns the matcher and the patterns' ids in pattern order. On a build
/// failure returns [`TokenizerError::InvalidVocab`].
fn build_added(
    tokens: &[String],
    token_types: &[i32],
) -> Result<(AhoCorasick, Vec<u32>), TokenizerError> {
    let mut added_patterns: Vec<&str> = Vec::new();
    let mut added_ids: Vec<u32> = Vec::new();
    for (index, (token, kind)) in tokens.iter().zip(token_types.iter()).enumerate() {
        if matches!(*kind, TOKEN_TYPE_CONTROL | TOKEN_TYPE_USER_DEFINED) {
            added_patterns.push(token);
            added_ids.push(to_id(index)?);
        }
    }
    let added = AhoCorasickBuilder::new()
        .match_kind(MatchKind::LeftmostLongest)
        .build(&added_patterns)
        .map_err(|error| TokenizerError::InvalidVocab(error.to_string()))?;
    Ok((added, added_ids))
}

/// Converts a vocabulary index into a token id.
fn to_id(index: usize) -> Result<u32, TokenizerError> {
    u32::try_from(index)
        .map_err(|_| TokenizerError::InvalidVocab("vocabulary larger than u32::MAX".to_owned()))
}

/// Checks that `id` names a control (special) token.
fn check_special(id: u32, key: &'static str, token_types: &[i32]) -> Result<(), TokenizerError> {
    if token_types.get(id as usize) == Some(&TOKEN_TYPE_CONTROL) {
        Ok(())
    } else {
        Err(TokenizerError::InvalidSpecial {
            key,
            id: u64::from(id),
        })
    }
}

/// The error for a metadata value this tokenizer does not handle.
fn unsupported(key: &'static str, value: &str) -> TokenizerError {
    TokenizerError::Unsupported {
        key,
        value: value.to_owned(),
    }
}

/// Reads `key` as a string.
fn str_value<'a>(key: &'static str, md: &'a Metadata) -> Result<&'a str, TokenizerError> {
    let value = md.get(key).ok_or(TokenizerError::MissingKey(key))?;
    value.as_str().ok_or(TokenizerError::WrongType(key))
}

/// Checks that `key` holds the string `expected`.
fn require_str(key: &'static str, md: &Metadata, expected: &str) -> Result<(), TokenizerError> {
    match str_value(key, md)? {
        value if value == expected => Ok(()),
        other => Err(unsupported(key, other)),
    }
}

/// Reads `key` as an array of owned strings.
fn string_array(key: &'static str, md: &Metadata) -> Result<Vec<String>, TokenizerError> {
    Ok(str_array(key, md)?.into_iter().map(str::to_owned).collect())
}

/// Reads `key` as an array of strings borrowed from `md`.
fn str_array<'a>(key: &'static str, md: &'a Metadata) -> Result<Vec<&'a str>, TokenizerError> {
    let Some(value) = md.get(key) else {
        return Err(TokenizerError::MissingKey(key));
    };
    let Some(items) = value.as_array() else {
        return Err(TokenizerError::WrongType(key));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item.as_str() {
            Some(text) => out.push(text),
            None => return Err(TokenizerError::WrongType(key)),
        }
    }
    Ok(out)
}

/// Reads `key` as an array of token types.
fn token_type_array(key: &'static str, md: &Metadata) -> Result<Vec<i32>, TokenizerError> {
    let Some(value) = md.get(key) else {
        return Err(TokenizerError::MissingKey(key));
    };
    let Some(items) = value.as_array() else {
        return Err(TokenizerError::WrongType(key));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(raw) = item.as_u64() else {
            return Err(TokenizerError::WrongType(key));
        };
        out.push(i32::try_from(raw).map_err(|_| TokenizerError::WrongType(key))?);
    }
    Ok(out)
}

/// Reads a required special-token id.
fn special_id(key: &'static str, md: &Metadata) -> Result<u32, TokenizerError> {
    let Some(value) = md.get(key) else {
        return Err(TokenizerError::MissingKey(key));
    };
    let Some(raw) = value.as_u64() else {
        return Err(TokenizerError::WrongType(key));
    };
    u32::try_from(raw).map_err(|_| TokenizerError::InvalidSpecial { key, id: raw })
}

/// Reads an optional special-token id.
fn optional_special_id(key: &'static str, md: &Metadata) -> Result<Option<u32>, TokenizerError> {
    if md.get(key).is_none() {
        return Ok(None);
    }
    special_id(key, md).map(Some)
}

/// Reads an optional flag, `false` when absent.
fn flag(key: &'static str, md: &Metadata) -> Result<bool, TokenizerError> {
    match md.get(key) {
        None => Ok(false),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(TokenizerError::WrongType(key)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Merge lines of the tiny tokenizer, in rank order.
    const TINY_MERGES: [&str; 5] = ["h e", "l l", "he ll", "hell o", "Ġ w"];

    /// The 256 byte chars in byte order, then the merged and special tokens.
    fn tiny_tokens() -> Vec<String> {
        let bytes = ByteLevel::build();
        let mut tokens: Vec<String> = (0..byte_level::ALPHABET)
            .map(|byte| bytes.char_of(byte).to_string())
            .collect();
        tokens.extend([
            "he".to_owned(),
            "ll".to_owned(),
            "hell".to_owned(),
            "hello".to_owned(),
            "Ġw".to_owned(),
            "<|im_start|>".to_owned(),
            "<think>".to_owned(),
            "Ġworld".to_owned(),
        ]);
        tokens
    }

    /// Token types of [`tiny_tokens`]: id 261 is control, id 262 user-defined.
    fn tiny_types() -> Vec<i32> {
        let mut types = vec![TOKEN_TYPE_NORMAL; tiny_tokens().len()];
        types[261] = TOKEN_TYPE_CONTROL;
        types[262] = TOKEN_TYPE_USER_DEFINED;
        types
    }

    /// The control token of [`tiny_types`] as the end and the beginning.
    const TINY_SPECIAL: SpecialTokens = SpecialTokens {
        eos: 261,
        pad: None,
        bos: Some(261),
        adds_bos: false,
    };

    /// A tokenizer of [`tiny_tokens`] with some parts of its own.
    fn build(
        tokens: Vec<String>,
        types: Vec<i32>,
        merges: &[&str],
    ) -> Result<Tokenizer, TokenizerError> {
        Tokenizer::new(PreTokenizer::Qwen4, tokens, types, merges, TINY_SPECIAL)
    }

    /// The tiny tokenizer shared by the unit tests.
    fn tiny() -> Tokenizer {
        build(tiny_tokens(), tiny_types(), &TINY_MERGES).expect("the tiny tokenizer must be valid")
    }

    #[test]
    fn a_raw_text_begins_with_the_bos_the_model_adds() {
        let mut tok = tiny();
        assert_eq!(tok.encode_raw("hello"), vec![259]);
        tok.special.adds_bos = true;
        assert_eq!(tok.encode_raw("hello"), vec![261, 259]);
        assert_eq!(tok.encode("hello", true), vec![259]);
    }

    #[test]
    fn a_raw_text_that_spells_the_bos_gets_no_second_one() {
        let mut tok = tiny();
        tok.special.adds_bos = true;
        let bos = tok.id_to_token(261).expect("the BOS is a token").to_owned();
        assert_eq!(tok.encode_raw(&format!("{bos}hello")), vec![261, 259]);
        assert_eq!(tok.encode_raw(&format!("{bos}{bos}")), vec![261, 261]);
    }

    #[test]
    fn added_tokens_are_listed_with_their_ids() {
        let added: Vec<_> = tiny()
            .added_tokens()
            .map(|(t, id)| (t.to_owned(), id))
            .collect();
        assert_eq!(
            added,
            [
                ("<|im_start|>".to_owned(), 261),
                ("<think>".to_owned(), 262)
            ]
        );
    }

    #[test]
    fn a_marked_token_is_read_as_its_characters() {
        let tok = tiny();
        let marked = tok.encode_marked("<__Q__think><think>", "__Q__");
        let mut want = tok.encode("<think>", false);
        want.push(262);
        assert_eq!(marked, want);
    }

    #[test]
    fn whole_pieces_that_are_tokens_are_kept() {
        let tok = tiny();
        assert_eq!(tok.encode("hello", true), vec![259]);
        assert_eq!(tok.encode(" world", true), vec![263]);
    }

    #[test]
    fn ignore_merges_falls_back_to_byte_tokens() {
        let tok = tiny();
        assert_eq!(tok.encode(" wor", true), vec![260, 111, 114]);
        assert_eq!(tok.encode("hellx", true), vec![258, 120]);
    }

    #[test]
    fn added_tokens_are_split_out() {
        let tok = tiny();
        assert_eq!(
            tok.encode("<|im_start|>hello<think>", true),
            vec![261, 259, 262]
        );
        let plain = tok.encode("<|im_start|>hello<think>", false);
        assert!(!plain.contains(&261));
        assert!(!plain.contains(&262));
    }

    #[test]
    fn decode_reverses_encode() {
        let tok = tiny();
        assert_eq!(
            tok.decode(&[261, 259, 262], false),
            "<|im_start|>hello<think>"
        );
        assert_eq!(tok.decode(&[261, 259, 262], true), "hello<think>");
    }

    #[test]
    fn one_token_gives_its_bytes() {
        let tok = tiny();
        // A byte token holds part of a character, a word token a space.
        assert_eq!(tok.token_bytes(0xe2), Some(vec![0xe2]));
        assert_eq!(tok.token_bytes(260), Some(b" w".to_vec()));
        assert_eq!(tok.token_bytes(262), Some(b"<think>".to_vec()));
        assert_eq!(tok.token_bytes(1_000_000), None);
    }

    #[test]
    fn round_trip_through_byte_tokens() {
        let tok = tiny();
        let text = "Così è, 東京 🙂\n\t  x";
        assert_eq!(tok.decode(&tok.encode(text, true), false), text);
    }

    #[test]
    fn rejects_duplicate_tokens() {
        let mut tokens = tiny_tokens();
        let mut types = tiny_types();
        tokens.push(tokens[0].clone());
        types.push(TOKEN_TYPE_NORMAL);
        let error = build(tokens, types, &TINY_MERGES).unwrap_err();
        assert!(matches!(error, TokenizerError::InvalidVocab(_)));
    }

    #[test]
    fn rejects_malformed_merges() {
        let error = build(tiny_tokens(), tiny_types(), &["h"]).unwrap_err();
        assert_eq!(
            error,
            TokenizerError::InvalidMerge {
                index: 0,
                merge: "h".to_owned()
            }
        );
        let error = build(tiny_tokens(), tiny_types(), &["x q"]).unwrap_err();
        assert_eq!(
            error,
            TokenizerError::InvalidMerge {
                index: 0,
                merge: "x q".to_owned()
            }
        );
    }

    #[test]
    fn rejects_special_ids_of_the_wrong_type() {
        let mut types = tiny_types();
        types[261] = TOKEN_TYPE_NORMAL;
        let error = build(tiny_tokens(), types, &TINY_MERGES).unwrap_err();
        assert_eq!(
            error,
            TokenizerError::InvalidSpecial {
                key: "tokenizer.ggml.eos_token_id",
                id: 261
            }
        );
    }
}
