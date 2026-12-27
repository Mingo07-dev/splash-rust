//! Pre-tokenizer split of the pipelines a GGUF file names.
//!
//! The `inkling2` pattern is copied from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! install/gguf.py (Apache-2.0; see NOTICE).

use fancy_regex::Regex;

/// The pre-tokenizers a GGUF file may name (`tokenizer.ggml.pre`).
///
/// Both take a piece the vocabulary holds whole as that token before any merge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizer {
    /// Qwen4's: every digit on its own.
    Qwen4,
    /// Inkling 2's, which Muse Glimmer shares: digits in runs of up to three.
    Inkling2,
}

impl PreTokenizer {
    /// The pre-tokenizer called `name` in GGUF metadata.
    pub(crate) fn named(name: &str) -> Option<Self> {
        match name {
            "qwen4" => Some(Self::Qwen4),
            "inkling2" => Some(Self::Inkling2),
            _ => None,
        }
    }

    /// The regex that splits text into pieces (HF `Split`, `isolated`).
    pub(crate) fn pattern(self) -> &'static str {
        match self {
            Self::Qwen4 => QWEN4_PATTERN,
            Self::Inkling2 => INKLING2_PATTERN,
        }
    }
}

const QWEN4_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const INKLING2_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// Splits `text` into pre-tokenizer pieces, keeping the gaps between matches.
///
/// Empty pieces are dropped. On a regex error, which only backtracking
/// limits cause, the whole remaining text becomes one piece.
pub(crate) fn split_pieces<'a>(re: &Regex, text: &'a str) -> Vec<&'a str> {
    let mut pieces: Vec<&'a str> = Vec::new();
    let mut cursor = 0usize;
    for found in re.find_iter(text) {
        let Ok(m) = found else {
            break;
        };
        if m.start() > cursor {
            pieces.push(&text[cursor..m.start()]);
        }
        if m.end() > m.start() {
            pieces.push(m.as_str());
        }
        cursor = m.end();
    }
    if cursor < text.len() {
        pieces.push(&text[cursor..]);
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(pre: PreTokenizer, text: &str) -> Vec<&str> {
        let re = Regex::new(pre.pattern()).expect("the pattern must compile");
        split_pieces(&re, text)
    }

    #[test]
    fn qwen4_splits_matches_and_gaps_in_order() {
        assert_eq!(
            pieces(PreTokenizer::Qwen4, "Hello, world!  It's 2026\n\n"),
            [
                "Hello", ",", " world", "!", " ", " It", "'s", " ", "2", "0", "2", "6", "\n\n"
            ]
        );
    }

    #[test]
    fn inkling2_keeps_contractions_and_runs_of_three_digits() {
        assert_eq!(
            pieces(PreTokenizer::Inkling2, "It's 2026, camelCase //\n"),
            ["It's", " ", "202", "6", ",", " camel", "Case", " //\n"]
        );
    }
}
