//! Pre-tokenizer split of the pipelines a GGUF file names.
//!
//! The `inkling2` pattern is copied from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! install/gguf.py (Apache-2.0; see NOTICE). The `tekken-num3` one is that of
//! the model's own `tekken.json` (version 15), but for its digits: see
//! [`thousands`].

use fancy_regex::Regex;

use crate::error::TokenizerError;

/// The pre-tokenizers a GGUF file may name (`tokenizer.ggml.pre`).
///
/// All take a piece the vocabulary holds whole as that token before any merge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizer {
    /// Qwen4's: every digit on its own.
    Qwen4,
    /// Inkling 2's, which Muse Glimmer shares: digits in runs of up to three.
    Inkling2,
    /// Mistral's of NemoChonk: digits in groups of three from the right, as a
    /// long number is written.
    TekkenNum3,
}

impl PreTokenizer {
    /// The pre-tokenizer called `name` in GGUF metadata.
    pub(crate) fn named(name: &str) -> Option<Self> {
        match name {
            "qwen4" => Some(Self::Qwen4),
            "inkling2" => Some(Self::Inkling2),
            "tekken-num3" => Some(Self::TekkenNum3),
            _ => None,
        }
    }

    /// The name, in GGUF metadata, of the pre-tokenizer whose regex a
    /// `tokenizer.json` holds.
    pub fn name_of(pattern: &str) -> Option<&'static str> {
        // The regex here of NemoChonk's is not the model's own.
        let named = ["qwen4", "inkling2"].into_iter();
        let mut named = named.filter(|name| Self::named(name).map(Self::pattern) == Some(pattern));
        named.next()
    }

    /// The regex that splits text into pieces (HF `Split`, `isolated`).
    pub fn pattern(self) -> &'static str {
        match self {
            Self::Qwen4 => QWEN4_PATTERN,
            Self::Inkling2 => INKLING2_PATTERN,
            Self::TekkenNum3 => TEKKEN_NUM3_PATTERN,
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

/// A run of digits is one match, for [`thousands`] to split.
const TEKKEN_NUM3_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// Splits text into the pieces of one pre-tokenizer.
#[derive(Debug)]
pub(crate) struct Splitter {
    pre: PreTokenizer,
    regex: Regex,
}

impl Splitter {
    pub(crate) fn new(pre: PreTokenizer) -> Result<Self, TokenizerError> {
        let regex =
            Regex::new(pre.pattern()).map_err(|error| TokenizerError::Regex(error.to_string()))?;
        Ok(Self { pre, regex })
    }

    /// The pieces of `text`, with the gaps between matches.
    ///
    /// Empty pieces are dropped. On a regex error, which only backtracking
    /// limits cause, the whole remaining text becomes one piece.
    pub(crate) fn split<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut pieces: Vec<&'a str> = Vec::new();
        let mut cursor = 0usize;
        for found in self.regex.find_iter(text) {
            let Ok(m) = found else {
                break;
            };
            if m.start() > cursor {
                pieces.push(&text[cursor..m.start()]);
            }
            let grouped = self.pre == PreTokenizer::TekkenNum3;
            if grouped && m.as_str().starts_with(char::is_numeric) {
                pieces.extend(thousands(m.as_str()));
            } else if m.end() > m.start() {
                pieces.push(m.as_str());
            }
            cursor = m.end();
        }
        if cursor < text.len() {
            pieces.push(&text[cursor..]);
        }
        pieces
    }
}

/// Groups of three digits, of which only the first may be shorter.
///
/// The model's own pattern finds each group by looking ahead to the end of the
/// run, in a time that grows as the square of its length.
fn thousands(digits: &str) -> impl Iterator<Item = &str> {
    let starts: Vec<usize> = digits.char_indices().map(|(at, _)| at).collect();
    let first = starts.len() % 3;
    let mut cuts: Vec<usize> = starts.into_iter().skip(first).step_by(3).collect();
    if first > 0 {
        cuts.insert(0, 0);
    }
    let ends: Vec<usize> = cuts.iter().skip(1).copied().chain([digits.len()]).collect();
    cuts.into_iter()
        .zip(ends)
        .map(|(start, end)| &digits[start..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(pre: PreTokenizer, text: &str) -> Vec<&str> {
        let splitter = Splitter::new(pre).expect("the pattern must compile");
        splitter.split(text)
    }

    #[test]
    fn a_regex_names_its_pre_tokenizer() {
        for name in ["qwen4", "inkling2"] {
            let pattern = PreTokenizer::named(name).unwrap().pattern();
            assert_eq!(PreTokenizer::name_of(pattern), Some(name));
        }
        assert_eq!(PreTokenizer::name_of(r"\s+"), None);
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
    #[test]
    fn tekken_groups_digits_from_the_right() {
        assert_eq!(
            pieces(PreTokenizer::TekkenNum3, "It's 1234567, 2026 12 //\n"),
            [
                "It", "'s", " ", "1", "234", "567", ",", " ", "2", "026", " ", "12", " //\n"
            ]
        );
        assert_eq!(pieces(PreTokenizer::TekkenNum3, "๑๒๓๔"), ["๑", "๒๓๔"]);
    }

    /// The digits as the model's own pattern splits them.
    #[test]
    fn tekken_groups_digits_as_its_own_pattern_does() {
        let own = Regex::new(r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}");
        let own = own.expect("the pattern must compile");
        for length in 1..=20 {
            let digits = "1234567890".repeat(2)[..length].to_owned();
            let found = own.find_iter(&digits);
            let want: Vec<&str> = found
                .map(|m| m.expect("no limit is met").as_str())
                .collect();
            assert_eq!(pieces(PreTokenizer::TekkenNum3, &digits), want);
        }
    }

    #[test]
    fn a_number_as_long_as_a_request_is_split() {
        let digits = "7".repeat(1_000_000);
        assert_eq!(
            pieces(PreTokenizer::TekkenNum3, &digits).len(),
            1_000_000_usize.div_ceil(3)
        );
    }
}
