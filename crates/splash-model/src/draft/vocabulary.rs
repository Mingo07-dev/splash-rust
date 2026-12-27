//! The part of the vocabulary a draft proposes from: its head reads fewer
//! weights than the whole one, and what the text has kept to so far it nearly
//! always goes on in.
//!
//! The parts and their rule are paperniuk/splash 1.8.2-m1's (9fbac1ee),
//! runtime/model/QwenHybridLayout.hpp and DFlashDraft.cpp (Apache-2.0; see
//! NOTICE), but for the Latin one: the text of most languages of Latin scripts
//! has tokens all over the vocabulary's last third, whose weights are gathered.

use splash_gguf::GgufFile;
use splash_metal::{Buffer, CommandGraph, Device};
use splash_tokenizer::Tokenizer;

use crate::Result;
use crate::ops::{Columns, Input, LinearOps, LinearScratch, Target};
use crate::planes::Planes;
use crate::quant::TILE_ROWS;
use crate::qwen4::graph::Model;
use crate::qwen4::weights::WeightLoader;

/// Tokens of the text, the last one included, that must lie in a part for the
/// draft to propose from it.
pub(crate) const WINDOW: usize = 64;

/// The Qwen vocabulary these parts are of.
const TOKENS: u32 = 248_320;
/// Its last tokens, which every part has: the chat, tool and thinking ones.
const SPECIAL: u32 = 248_000;
/// Where the commonest tokens of Latin scripts and code end.
const COMMON: u32 = 95_744;
/// Where the Chinese ones after them end. The rest is of every script.
const CHINESE: u32 = 148_288;

/// Some tokens of the vocabulary, in order.
struct Part {
    tokens: Vec<u32>,
    /// Whether each token of the vocabulary is one of them.
    held: Vec<bool>,
}

impl Part {
    fn new(tokens: impl Iterator<Item = u32>) -> Self {
        let tokens: Vec<u32> = tokens.collect();
        let mut held = vec![false; tokens.last().map_or(0, |&last| last as usize + 1)];
        for &token in &tokens {
            held[token as usize] = true;
        }
        Self { tokens, held }
    }

    /// The first tokens up to `end`, `more` and the special ones.
    fn with_special(end: u32, more: &[u32]) -> Self {
        let more = more.iter().copied();
        Self::new((0..end).chain(more).chain(SPECIAL..TOKENS))
    }

    fn has(&self, token: u32) -> bool {
        self.held.get(token as usize) == Some(&true)
    }
}

/// The head over some of the vocabulary.
pub(crate) struct DraftHead {
    /// Of the tokens of `part`, in their order.
    weights: Vec<Planes>,
    part: Part,
    pub(crate) columns: Columns,
}

impl DraftHead {
    /// The heads to propose with of the `target` in `file`, the smallest first
    /// and the whole one last.
    pub(crate) fn of(device: &Device, file: &GgufFile, target: &Model<'_>) -> Result<Vec<Self>> {
        let whole = &target.head.output;
        let head = |weights, part: Part| -> Result<Self> {
            Ok(Self {
                weights,
                columns: Columns::new(device, &part.tokens)?,
                part,
            })
        };
        let mut heads = Vec::new();
        if whole.rows == TOKENS {
            let common = || whole.rows_in(0..COMMON);
            let special = || whole.rows_in(SPECIAL..TOKENS);
            let texts = Tokenizer::vocabulary_bytes(&file.header().metadata)?;
            let latin = latin_tokens(&texts);
            let gathered = WeightLoader::new(device, file, &target.dims).head_of(&latin)?;
            heads.push(head(
                vec![common()?, special()?],
                Part::with_special(COMMON, &[]),
            )?);
            heads.push(head(
                vec![common()?, gathered, special()?],
                Part::with_special(COMMON, &latin),
            )?);
            heads.push(head(
                vec![whole.rows_in(0..CHINESE)?, special()?],
                Part::with_special(CHINESE, &[]),
            )?);
        }
        heads.push(head(vec![whole.clone()], Part::new(0..whole.rows))?);
        Ok(heads)
    }

    pub(crate) fn segments(&self) -> Vec<&Planes> {
        self.weights.iter().collect()
    }

    /// The f32 `logits` of `rows` normed rows, by this head's columns.
    pub(crate) fn project(
        &self,
        graph: &mut CommandGraph,
        linear: LinearOps,
        normed: &Buffer,
        logits: &Buffer,
        rows: u32,
        scratch: &LinearScratch,
    ) -> Result<()> {
        let target = Target::f32(logits, self.columns.count);
        let input = Input::Rows(normed);
        linear.project(graph, &self.segments(), input, target, rows, scratch)
    }
}

/// The first of `heads` that has the `anchor` and the `recent` tokens before
/// it; the last one has every token.
pub(crate) fn narrowest<'a>(
    heads: &'a [DraftHead],
    recent: &[u32],
    anchor: u32,
) -> Option<&'a DraftHead> {
    heads.iter().find(|head| covers(&head.part, recent, anchor))
}

fn covers(part: &Part, recent: &[u32], anchor: u32) -> bool {
    let read = &recent[recent.len().saturating_sub(WINDOW - 1)..];
    read.iter().chain([&anchor]).all(|&token| part.has(token))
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

    /// How many tokens the first part has that covers these, the Latin ones
    /// being 150,000 and 150,001.
    fn tokens(recent: &[u32], anchor: u32) -> usize {
        let parts = [
            Part::with_special(COMMON, &[]),
            Part::with_special(COMMON, &[150_000, 150_001]),
            Part::with_special(CHINESE, &[]),
            Part::new(0..TOKENS),
        ];
        let mut parts = parts.iter();
        let part = parts.find(|part| covers(part, recent, anchor));
        part.unwrap().tokens.len()
    }

    #[test]
    fn a_part_has_the_text_so_far() {
        assert_eq!(tokens(&[], 5), 96_064);
        assert_eq!(tokens(&[95_743, 248_000, 248_319], 0), 96_064);
        assert_eq!(tokens(&[95_744], 0), 148_608);
        assert_eq!(tokens(&[5], 148_287), 148_608);
        assert_eq!(tokens(&[150_000, 248_000], 150_001), 96_066);
        assert_eq!(tokens(&[5], 148_288), TOKENS as usize);
        assert_eq!(tokens(&[150_000], 95_744), TOKENS as usize);
        assert_eq!(tokens(&[247_999, 5], 5), TOKENS as usize);
    }

    #[test]
    fn what_came_long_ago_does_not_count() {
        let mut recent = vec![5; WINDOW];
        recent[0] = 200_000;
        assert_eq!(tokens(&recent, 5), 96_064);
        recent[1] = 200_000;
        assert_eq!(tokens(&recent, 5), TOKENS as usize);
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
