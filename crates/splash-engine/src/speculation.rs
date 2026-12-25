//! Guessing the next tokens of one sequence with a draft.

use splash_metal::{CommandGraph, Device};
use splash_model::draft::{
    Draft, DraftCheckpoint, DraftContext, DraftScratch, Guess, drawn_chain, greedy_chain,
};
use splash_model::ops::{DRAFT_ROWS, Drawn, Lattice};
use splash_model::qwen4::dimensions::STOP_TOKENS;
use splash_model::qwen4::graph::{Model, Scratch, Step};
use splash_model::{ModelError, Result};

/// Milliseconds of a cycle that tries 0, 1, ... guesses, on an M1 Max after a
/// few hundred tokens.
const CYCLE_COSTS: [f32; DRAFT_ROWS as usize] = [34.9, 37.3, 39.8, 41.5, 43.5, 45.3, 46.8, 48.6];

/// The logistic fit of how often a drawn token is kept by the logit of its
/// share: 9948 tokens after the oracle's 20 prompts, by the model's default
/// sampling. Its position tells nothing more.
const KEPT_SLOPE: f32 = 0.5;
const KEPT_BIAS: f32 = -0.4;

/// A draft and what it has read of a sequence.
pub(crate) struct Speculation<'a> {
    draft: &'a Draft,
    context: DraftContext,
    scratch: DraftScratch,
}

impl<'a> Speculation<'a> {
    /// Nothing read yet, for steps of up to `rows` rows.
    pub(crate) fn new(device: &Device, draft: &'a Draft, rows: u32) -> Result<Self> {
        Ok(Self {
            draft,
            context: draft.context(device)?,
            scratch: draft.scratch(device, rows)?,
        })
    }

    /// What brings back all it has read so far with [`Self::restore`]. No pass
    /// of the draft may be running, here and there.
    pub(crate) fn checkpoint(&self) -> Result<DraftCheckpoint> {
        self.context.checkpoint()
    }

    pub(crate) fn restore(&mut self, checkpoint: &DraftCheckpoint) -> Result<()> {
        self.context.restore(checkpoint)
    }

    /// Reads the first rows of `step`, those of `tokens`, which `scratch` captured.
    pub(crate) fn follow(
        &mut self,
        graph: &mut CommandGraph,
        device: &Device,
        scratch: &Scratch,
        step: &Step,
        tokens: &[u32],
    ) -> Result<()> {
        let captures = scratch.captures();
        let captures = captures.ok_or(ModelError::Unsupported("a draft without rows".into()))?;
        let start = step.kv.lanes[0].committed;
        let (context, captured) = (&mut self.context, &captures.rows);
        self.draft.follow(
            graph,
            device,
            context,
            captured,
            start,
            tokens,
            &self.scratch,
        )
    }

    /// The candidates to come after `anchor`, itself after all that was read.
    /// Runs `graph` with what they take.
    pub(crate) fn lattice(
        &self,
        mut graph: CommandGraph,
        device: &Device,
        model: &Model<'_>,
        anchor: u32,
    ) -> Result<Lattice> {
        let (context, scratch) = (&self.context, &self.scratch);
        self.draft
            .propose(&mut graph, device, model, context, anchor, scratch)?;
        device.run(&graph)?;
        self.draft.lattice(scratch)
    }
}

/// A token and what a draft guesses after it, for a step to verify.
pub(crate) struct Chain {
    /// One a row, the first of them certain.
    pub(crate) tokens: Vec<u32>,
    /// If the guesses were drawn, what after each row, also after the last one
    /// as far as there was a guess.
    pub(crate) drawn: Vec<Drawn>,
}

impl Chain {
    /// The guesses of `lattice` after `anchor`, up to `room`, as far as trying
    /// them is worth its time: the likeliest, or those that `draws`, a
    /// temperature and a noise, picks.
    pub(crate) fn new(
        anchor: u32,
        lattice: &Lattice,
        draws: Option<(f32, u64)>,
        room: usize,
    ) -> Self {
        let mut tokens = vec![anchor];
        let mut drawn = Vec::new();
        match draws {
            None => {
                let chain = greedy_chain(lattice, &STOP_TOKENS);
                let tried = &chain[..worth_trying(&chain).min(room)];
                tokens.extend(tried.iter().map(|guess| guess.token));
            }
            Some((temperature, noise)) => {
                drawn = drawn_chain(lattice, temperature, noise);
                let tried = worth_following(&drawn).min(room);
                tokens.extend(drawn[..tried].iter().map(Drawn::token));
                // The last row tests the guess after it even if no row tries it:
                // left out for what it is, it would come less often.
                drawn.truncate(tried + 1);
            }
        }
        Self { tokens, drawn }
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

/// How many tokens of a drawn `chain` to try. Whether one is tried depends on
/// it and on those before it alone: decided by a later one, which is tested
/// only in a row that is run, that one would come more or less often than the
/// model has it.
fn worth_following(chain: &[Drawn]) -> usize {
    let (mut tokens, mut chance) = (1.0, 1.0);
    let costs = CYCLE_COSTS.windows(2).map(|cost| cost[1] / cost[0]);
    let worth = |(drawn, dearer): &(&Drawn, f32)| {
        chance *= keep_chance(drawn.shares[drawn.place]);
        let before = tokens;
        tokens += chance;
        tokens > before * dearer && !STOP_TOKENS.contains(&drawn.token())
    };
    chain.iter().zip(costs).take_while(worth).count()
}

/// How likely the target keeps a token that the draft drew with such a `share`,
/// if it kept those before.
fn keep_chance(share: f32) -> f32 {
    let share = share.clamp(1e-6, 1.0 - 1e-6);
    let logit = KEPT_SLOPE * (share / (1.0 - share)).ln() + KEPT_BIAS;
    1.0 / (1.0 + (-logit).exp())
}

#[cfg(test)]
mod tests {
    use splash_model::ops::CANDIDATES;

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

    /// A chain of tokens drawn with such shares.
    fn drawn(shares: &[f32]) -> Vec<Drawn> {
        let drawn = |&share| Drawn {
            candidates: [0; CANDIDATES as usize],
            shares: [share; CANDIDATES as usize],
            place: 0,
        };
        shares.iter().map(drawn).collect()
    }

    #[test]
    fn drawn_tokens_are_tried_while_each_is_worth_its_row() {
        assert_eq!(worth_following(&drawn(&[0.99; 7])), 7);
        assert_eq!(worth_following(&drawn(&[0.99, 0.99, 1e-4, 0.99])), 2);
        assert_eq!(worth_following(&drawn(&[1e-4; 7])), 0);
        // After a stop nothing is kept.
        let mut stopped = drawn(&[0.99; 7]);
        stopped[3].candidates[0] = STOP_TOKENS[0];
        assert_eq!(worth_following(&stopped), 3);
    }

    #[test]
    fn a_draw_decides_nothing_about_those_before_it() {
        let shares = [0.9, 0.3, 0.6, 0.1, 0.8, 0.4, 0.02];
        for later in 1..shares.len() {
            let tried = worth_following(&drawn(&shares)).min(later);
            for other in [1e-4, 0.5, 0.99] {
                let mut shares = shares;
                shares[later..].fill(other);
                assert_eq!(worth_following(&drawn(&shares)).min(later), tried);
            }
        }
    }
}
