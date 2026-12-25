//! The part of the vocabulary a draft proposes from: its head reads fewer
//! weights than the whole one, and what the text has kept to so far it nearly
//! always goes on in.
//!
//! The parts and their rule are paperniuk/splash 1.8.2-m1's (9fbac1ee),
//! runtime/model/QwenHybridLayout.hpp and DFlashDraft.cpp (Apache-2.0; see
//! NOTICE).

use splash_metal::{Buffer, CommandGraph};

use crate::Result;
use crate::ops::{Columns, Input, LinearOps, LinearScratch, Target};
use crate::qwen4::weights::Planes;

/// Tokens of the text, the last one included, that must lie in a part for the
/// draft to propose from it.
pub(crate) const WINDOW: usize = 64;

/// The Qwen vocabulary these parts are of.
const TOKENS: u32 = 248_320;
/// Its last tokens, which every part has: the chat, tool and thinking ones.
const SPECIAL: u32 = 248_000;
/// Where its parts end, the smallest first: every token of Latin scripts and
/// code comes before the first, the Chinese ones before the second.
const LEADING: [u32; 2] = [95_744, 148_288];

/// The head over some of the vocabulary: the first tokens, and the last ones.
pub(crate) struct DraftHead {
    parts: Vec<Planes>,
    pub(crate) columns: Columns,
}

impl DraftHead {
    /// The heads to propose with of a target's `whole` one, that itself last.
    pub(crate) fn of(whole: &Planes) -> Result<Vec<Self>> {
        let mut heads = Vec::new();
        if whole.rows == TOKENS {
            for leading in LEADING {
                heads.push(Self {
                    parts: vec![
                        whole.rows_in(0..leading)?,
                        whole.rows_in(SPECIAL..whole.rows)?,
                    ],
                    columns: Columns {
                        leading,
                        trailing: SPECIAL,
                        count: leading + whole.rows - SPECIAL,
                    },
                });
            }
        }
        heads.push(Self {
            parts: vec![whole.clone()],
            columns: Columns::all(whole.rows),
        });
        Ok(heads)
    }

    pub(crate) fn segments(&self) -> Vec<&Planes> {
        self.parts.iter().collect()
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
    let read = &recent[recent.len().saturating_sub(WINDOW - 1)..];
    let mut heads = heads.iter();
    heads.find(|head| read.iter().chain([&anchor]).all(|&t| head.columns.has(t)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heads() -> Vec<DraftHead> {
        let columns = LEADING.map(|leading| Columns {
            leading,
            trailing: SPECIAL,
            count: leading + TOKENS - SPECIAL,
        });
        let head = |columns| DraftHead {
            parts: Vec::new(),
            columns,
        };
        columns
            .into_iter()
            .chain([Columns::all(TOKENS)])
            .map(head)
            .collect()
    }

    fn columns(recent: &[u32], anchor: u32) -> u32 {
        narrowest(&heads(), recent, anchor).unwrap().columns.count
    }

    #[test]
    fn a_part_has_the_text_so_far() {
        assert_eq!(columns(&[], 5), 96_064);
        assert_eq!(columns(&[95_743, 248_000, 248_319], 0), 96_064);
        assert_eq!(columns(&[95_744], 0), 148_608);
        assert_eq!(columns(&[5], 148_287), 148_608);
        assert_eq!(columns(&[5], 148_288), TOKENS);
        assert_eq!(columns(&[247_999, 5], 5), TOKENS);
    }

    #[test]
    fn what_came_long_ago_does_not_count() {
        let mut recent = vec![5; WINDOW];
        recent[0] = 200_000;
        assert_eq!(columns(&recent, 5), 96_064);
        recent[1] = 200_000;
        assert_eq!(columns(&recent, 5), TOKENS);
    }
}
