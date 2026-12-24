//! Guessing the next tokens of one sequence with a draft.

use splash_metal::{CommandGraph, Device};
use splash_model::draft::{Draft, DraftContext, DraftScratch, Guess, greedy_chain};
use splash_model::ops::{DRAFT_ROWS, DRAFT_WINDOW};
use splash_model::qwen4::dimensions::STOP_TOKENS;
use splash_model::qwen4::graph::{Model, Scratch, Step};
use splash_model::{ModelError, Result};

/// Milliseconds of a cycle that tries 0, 1, ... guesses, on an M1 Max after a
/// few hundred tokens.
const CYCLE_COSTS: [f32; DRAFT_ROWS as usize] = [35.2, 37.8, 40.3, 42.4, 44.5, 46.4, 48.2, 49.9];

/// A draft and what it has read of a sequence.
pub(crate) struct Speculation<'a> {
    draft: &'a Draft,
    context: DraftContext,
    scratch: DraftScratch,
}

impl<'a> Speculation<'a> {
    /// Nothing read yet, for steps of up to `rows` rows of `model`.
    pub(crate) fn new(
        device: &Device,
        model: &Model<'_>,
        draft: &'a Draft,
        rows: u32,
    ) -> Result<Self> {
        Ok(Self {
            draft,
            context: draft.context(device)?,
            scratch: draft.scratch(device, model, rows)?,
        })
    }

    /// Whether the guesses after a prompt read its rows before the last `left`.
    pub(crate) fn reads_back(left: usize) -> bool {
        left < DRAFT_WINDOW as usize
    }

    /// Reads the first `rows` rows of `step`, which `scratch` captured.
    pub(crate) fn follow(
        &mut self,
        graph: &mut CommandGraph,
        device: &Device,
        scratch: &Scratch,
        step: &Step,
        rows: u32,
    ) -> Result<()> {
        let captures = scratch.captures();
        let captures = captures.ok_or(ModelError::Unsupported("a draft without rows".into()))?;
        let start = step.kv.lanes[0].committed;
        let (context, captured) = (&mut self.context, &captures.rows);
        self.draft
            .follow(graph, device, context, captured, start, rows, &self.scratch)
    }

    /// The tokens likely to come after `anchor`, itself after all that was
    /// read, as far as trying them is worth its time. Runs `graph` with what they take.
    pub(crate) fn guess(
        &self,
        mut graph: CommandGraph,
        device: &Device,
        model: &Model<'_>,
        anchor: u32,
    ) -> Result<Vec<u32>> {
        let (context, scratch) = (&self.context, &self.scratch);
        self.draft
            .propose(&mut graph, device, model, context, anchor, scratch)?;
        device.run(&graph)?;
        let mut chain = greedy_chain(&self.draft.lattice(scratch)?, &STOP_TOKENS);
        chain.truncate(worth_trying(&chain));
        Ok(chain.iter().map(|guess| guess.token).collect())
    }
}

/// How many guesses of `chain` to try for the most tokens in the same time.
fn worth_trying(chain: &[Guess]) -> usize {
    // The model's own next token comes whatever is tried.
    let mut tokens = 1.0;
    let mut best = (0, tokens / CYCLE_COSTS[0]);
    for (tried, (guess, cost)) in (1..).zip(chain.iter().zip(&CYCLE_COSTS[1..])) {
        tokens += guess.chance;
        if tokens / cost > best.1 {
            best = (tried, tokens / cost);
        }
    }
    best.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tried(chances: &[f32]) -> usize {
        let guess = |&chance| Guess { token: 0, chance };
        let chain: Vec<Guess> = chances.iter().map(guess).collect();
        worth_trying(&chain)
    }

    #[test]
    fn sure_guesses_are_all_tried() {
        assert_eq!(tried(&[1.0; 7]), 7);
        assert_eq!(tried(&[1.0; 3]), 3);
        assert_eq!(tried(&[]), 0);
    }

    #[test]
    fn unlikely_guesses_are_left_out() {
        assert_eq!(tried(&[0.02, 0.01]), 0);
        assert_eq!(tried(&[0.9, 0.8, 0.02, 0.01]), 2);
    }

    #[test]
    fn a_poor_guess_is_tried_for_the_good_ones_after_it() {
        // Alone the first would not pay for its row.
        let chances = [0.065; 7];
        assert_eq!(tried(&chances[..1]), 0);
        assert_eq!(tried(&chances), 7);
    }
}
