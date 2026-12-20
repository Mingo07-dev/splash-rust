//! Pre-tokenizer split of the `qwen4` pipeline.

use fancy_regex::Regex;

/// Pre-tokenizer regex of the `qwen4` pipeline (HF `Split`, `isolated`).
pub const QWEN4_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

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

    #[test]
    fn splits_matches_and_gaps_in_order() {
        let re = Regex::new(QWEN4_PATTERN).expect("the pattern must compile");
        assert_eq!(
            split_pieces(&re, "Hello, world!  It's 2026\n\n"),
            [
                "Hello", ",", " world", "!", " ", " It", "'s", " ", "2", "0", "2", "6", "\n\n"
            ]
        );
    }
}
