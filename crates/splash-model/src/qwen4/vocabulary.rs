//! The parts of the Qwen vocabulary that a draft proposes from.
//!
//! They are paperniuk/splash 1.8.2-m1's (9fbac1ee),
//! runtime/model/QwenHybridLayout.hpp (Apache-2.0; see NOTICE), but for the
//! Latin one: the text of most languages of Latin scripts has tokens all over
//! the vocabulary's last third, whose weights are gathered.

use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_tokenizer::Tokenizer;

use super::graph::Model;
use super::weights::WeightLoader;
use crate::Result;
use crate::draft::vocabulary::{DraftHead, Part};
use crate::quant::TILE_ROWS;

/// The Qwen vocabulary these parts are of.
const TOKENS: u32 = 248_320;
/// Its last tokens, which every part has: the chat, tool and thinking ones.
const SPECIAL: u32 = 248_000;
/// Where the commonest tokens of Latin scripts and code end.
const COMMON: u32 = 95_744;
/// Where the Chinese ones after them end. The rest is of every script.
const CHINESE: u32 = 148_288;

/// The heads of `model`, loaded from `file`, over parts of its vocabulary, the
/// smallest first: none if it is another one.
pub(super) fn narrower_heads(
    device: &Device,
    file: &GgufFile,
    model: &Model<'_>,
) -> Result<Vec<DraftHead>> {
    let whole = &model.head.output;
    if whole.rows != TOKENS {
        return Ok(Vec::new());
    }
    let common = || whole.rows_in(0..COMMON);
    let special = || whole.rows_in(SPECIAL..TOKENS);
    let texts = Tokenizer::vocabulary_bytes(&file.header().metadata)?;
    let latin = latin_tokens(&texts);
    let gathered = WeightLoader::new(device, file, &model.dims).head_of(&latin)?;
    let head = |weights, part| DraftHead::new(device, weights, part);
    Ok(vec![
        head(vec![common()?, special()?], with_special(COMMON, &[]))?,
        head(
            vec![common()?, gathered, special()?],
            with_special(COMMON, &latin),
        )?,
        head(
            vec![whole.rows_in(0..CHINESE)?, special()?],
            with_special(CHINESE, &[]),
        )?,
    ])
}

/// The first tokens up to `end`, `more` and the special ones.
fn with_special(end: u32, more: &[u32]) -> Part {
    let more = more.iter().copied();
    Part::new((0..end).chain(more).chain(SPECIAL..TOKENS))
}

/// The tokens after the Chinese ones whose text, of all the `texts`, is of
/// Latin scripts, with as many others as fill whole tiles.
fn latin_tokens(texts: &[Vec<u8>]) -> Vec<u32> {
    let is_latin = |&token: &u32| texts.get(token as usize).is_some_and(|text| latin(text));
    let (mut tokens, others): (Vec<u32>, Vec<u32>) = (CHINESE..SPECIAL).partition(is_latin);
    let missing = tokens.len().next_multiple_of(TILE_ROWS as usize) - tokens.len();
    tokens.extend(others.into_iter().take(missing));
    tokens.sort_unstable();
    tokens
}

/// Whether `text` has Latin letters, signs and symbols alone.
fn latin(text: &[u8]) -> bool {
    let of_latin = |c: char| {
        matches!(c, '\0'..='\u{24f}' | '\u{300}'..='\u{36f}' | '\u{1e00}'..='\u{1eff}')
            || matches!(c, '\u{2000}'..='\u{2bff}' | '\u{fe00}'..='\u{fe0f}' | '\u{1f000}'..='\u{1faff}')
    };
    std::str::from_utf8(text).is_ok_and(|text| text.chars().all(of_latin))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draft::vocabulary::WINDOW;

    /// Which part is the first that covers these, the Latin tokens being
    /// 150,000 and 150,001.
    fn first(recent: &[u32], anchor: u32) -> &'static str {
        let parts = [
            ("common", with_special(COMMON, &[])),
            ("latin", with_special(COMMON, &[150_000, 150_001])),
            ("chinese", with_special(CHINESE, &[])),
        ];
        let part = parts.iter().find(|(_, part)| part.covers(recent, anchor));
        part.map_or("whole", |(name, _)| name)
    }

    #[test]
    fn a_part_has_the_text_so_far() {
        assert_eq!(first(&[], 5), "common");
        assert_eq!(first(&[95_743, 248_000, 248_319], 0), "common");
        assert_eq!(first(&[95_744], 0), "chinese");
        assert_eq!(first(&[5], 148_287), "chinese");
        assert_eq!(first(&[150_000, 248_000], 150_001), "latin");
        assert_eq!(first(&[5], 148_288), "whole");
        assert_eq!(first(&[150_000], 95_744), "whole");
        assert_eq!(first(&[247_999, 5], 5), "whole");
    }

    #[test]
    fn what_came_long_ago_does_not_count() {
        let mut recent = vec![5; WINDOW];
        recent[0] = 200_000;
        assert_eq!(first(&recent, 5), "common");
        recent[1] = 200_000;
        assert_eq!(first(&recent, 5), "whole");
    }

    #[test]
    fn latin_text_has_no_letter_of_another_script() {
        for text in [" perché", "straße", "Việt", " → €", "🙂", "x1"] {
            assert!(latin(text.as_bytes()), "{text}");
        }
        for text in ["это", "日本", "ไทย", "aλ"] {
            assert!(!latin(text.as_bytes()), "{text}");
        }
        assert!(!latin(b"\xe6\x97"), "part of a character");
    }

    #[test]
    fn latin_tokens_fill_whole_tiles_in_order() {
        let mut texts = vec!["это".as_bytes().to_vec(); TOKENS as usize];
        for latin in [5, 148_400, 200_000, 248_100] {
            texts[latin] = b"perch".to_vec();
        }
        let tokens = latin_tokens(&texts);
        let fill = CHINESE..CHINESE + 62;
        assert_eq!(tokens, fill.chain([148_400, 200_000]).collect::<Vec<_>>());
    }
}
