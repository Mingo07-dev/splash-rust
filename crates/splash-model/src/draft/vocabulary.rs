//! The part of the vocabulary a draft proposes from: its head reads fewer
//! weights than the whole one, and what the text has kept to so far it nearly
//! always goes on in.
//!
//! The rule is paperniuk/splash 1.8.2-m1's (9fbac1ee),
//! runtime/model/DFlashDraft.cpp (Apache-2.0; see NOTICE).

use splash_metal::{Buffer, CommandGraph, Device};

use crate::Result;
use crate::ops::{Columns, Input, LinearOps, LinearScratch, Target};
use crate::planes::Planes;

/// Tokens of the text, the last one included, that must lie in a part for the
/// draft to propose from it.
pub(crate) const WINDOW: usize = 64;

/// Some tokens of the vocabulary, in order.
pub(crate) struct Part {
    tokens: Vec<u32>,
    /// Whether each token of the vocabulary is one of them.
    held: Vec<bool>,
}

impl Part {
    pub(crate) fn new(tokens: impl Iterator<Item = u32>) -> Self {
        let tokens: Vec<u32> = tokens.collect();
        let mut held = vec![false; tokens.last().map_or(0, |&last| last as usize + 1)];
        for &token in &tokens {
            held[token as usize] = true;
        }
        Self { tokens, held }
    }

    /// Whether it has the `anchor` and those of the `recent` tokens before it
    /// that count.
    pub(crate) fn covers(&self, recent: &[u32], anchor: u32) -> bool {
        let read = &recent[recent.len().saturating_sub(WINDOW - 1)..];
        read.iter().chain([&anchor]).all(|&token| self.has(token))
    }

    fn has(&self, token: u32) -> bool {
        self.held.get(token as usize) == Some(&true)
    }
}

/// The head over some of the vocabulary.
pub struct DraftHead {
    /// Of the tokens of `part`, in their order.
    weights: Vec<Planes>,
    part: Part,
    pub(crate) columns: Columns,
}

impl DraftHead {
    /// Of the `weights` of the tokens of `part`, in their order.
    pub(crate) fn new(device: &Device, weights: Vec<Planes>, part: Part) -> Result<Self> {
        Ok(Self {
            weights,
            columns: Columns::new(device, &part.tokens)?,
            part,
        })
    }

    /// Over the whole vocabulary.
    pub(crate) fn whole(device: &Device, weights: &Planes) -> Result<Self> {
        let tokens = Part::new(0..weights.rows);
        Self::new(device, vec![weights.clone()], tokens)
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
/// it.
pub(crate) fn narrowest<'a>(
    heads: &'a [DraftHead],
    recent: &[u32],
    anchor: u32,
) -> Option<&'a DraftHead> {
    heads.iter().find(|head| head.part.covers(recent, anchor))
}

/// Whether `text` has Latin letters, signs and symbols alone.
pub(crate) fn latin(text: &[u8]) -> bool {
    let of_latin = |c: char| {
        matches!(c, '\0'..='\u{24f}' | '\u{300}'..='\u{36f}' | '\u{1e00}'..='\u{1eff}')
            || matches!(c, '\u{2000}'..='\u{2bff}' | '\u{fe00}'..='\u{fe0f}' | '\u{1f000}'..='\u{1faff}')
    };
    std::str::from_utf8(text).is_ok_and(|text| text.chars().all(of_latin))
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
