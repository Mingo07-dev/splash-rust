//! Guessing the next tokens of one sequence with a draft.

use splash_metal::{Buffer, CommandGraph, Device};
use splash_model::draft::{
    Draft, DraftCheckpoint, DraftContext, DraftScratch, Guess, drawn_chain, greedy_guesses,
};
use splash_model::ops::{Drawn, Lattice, RowsAt, Tree, copy_rows, path_rows};
use splash_model::target::{TargetModel, TargetScratch};
use splash_model::{ModelError, Result};

/// The logistic fit of how often a drawn token is kept by the logit of its
/// share: 9948 tokens of M6 after the oracle's 20 prompts, by the model's
/// default sampling. Its position tells nothing more. Fitted to 5633 of Muse
/// Glimmer (0.48 and -0.14) it cuts its chains no better.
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

    /// Makes the rows of `path` the first ones that `scratch` captured, in their
    /// order.
    pub(crate) fn gather(
        &self,
        graph: &mut CommandGraph,
        scratch: &impl TargetScratch,
        path: u32,
    ) -> Result<()> {
        let dims = &self.draft.dims;
        let stride = dims.captured_layers.len() as u32 * dims.hidden;
        let buffer = captured(scratch)?;
        let at = |row| RowsAt {
            buffer,
            row,
            stride,
            column: 0,
        };
        // One at a time: a row may take the place of the next one to move.
        for (to, from) in (0..).zip(path_rows(path)).filter(|(to, from)| to != from) {
            copy_rows(graph, at(from), at(to), 1, stride);
        }
        Ok(())
    }

    /// Reads the first rows that `scratch` captured, those of `tokens`, the first
    /// of them at `start`.
    pub(crate) fn follow(
        &mut self,
        graph: &mut CommandGraph,
        device: &Device,
        scratch: &impl TargetScratch,
        start: u32,
        tokens: &[u32],
    ) -> Result<()> {
        let (context, captured) = (&mut self.context, captured(scratch)?);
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
        model: &impl TargetModel,
        anchor: u32,
    ) -> Result<Lattice> {
        let (context, scratch) = (&self.context, &self.scratch);
        self.draft
            .propose(&mut graph, device, model, context, anchor, scratch)?;
        device.run(&graph)?;
        self.draft.lattice(scratch)
    }
}

/// The target's rows that a draft reads.
fn captured(scratch: &impl TargetScratch) -> Result<&Buffer> {
    let captured = scratch.captured();
    captured.ok_or(ModelError::Unsupported("a draft without rows".into()))
}

/// A token and what a draft guesses after it, for a step to verify.
pub(crate) struct Trial {
    /// One a row, the first of them certain.
    pub(crate) tokens: Vec<u32>,
    /// What each row follows.
    pub(crate) tree: Tree,
    /// If the guesses were drawn, what after each row, also after the last one
    /// as far as there was a guess.
    pub(crate) drawn: Vec<Drawn>,
}

impl Trial {
    /// The likeliest guesses of `lattice` after `anchor`, up to `room`, as far
    /// as trying them is worth its time; without `spares`, only those that
    /// follow each other.
    pub(crate) fn greedy<M: TargetModel>(
        anchor: u32,
        lattice: &Lattice,
        room: usize,
        spares: bool,
    ) -> Result<Self> {
        let mut guesses = greedy_guesses(lattice, M::STOP_TOKENS);
        guesses.retain(|guess| spares || !guess.spare);
        // A guess is as likely as the one it follows at most, and of two alike
        // the earlier stays before the other: what is left follows what is left.
        guesses.sort_by(|a, b| b.chance.total_cmp(&a.chance));
        guesses.truncate(worth_trying::<M>(&guesses).min(room));
        // What goes on is the last row of its position.
        guesses.sort_by_key(|guess| (guess.position, !guess.spare));
        let mut parents: Vec<u32> = Vec::new();
        let mut before = None;
        for (row, guess) in guesses.iter().enumerate() {
            parents.push(match before {
                Some(before) if before == guess.position => parents[row - 1],
                _ => row as u32,
            });
            before = Some(guess.position);
        }
        let tokens = guesses.iter().map(|guess| guess.token);
        Ok(Self {
            tokens: [anchor].into_iter().chain(tokens).collect(),
            tree: Tree::after(&parents)?,
            drawn: Vec::new(),
        })
    }

    /// Guesses of `lattice` after `anchor`, up to `room`, each drawn at
    /// `temperature` with `noise`, as far as trying them is worth its time.
    pub(crate) fn drawn<M: TargetModel>(
        anchor: u32,
        lattice: &Lattice,
        room: usize,
        (temperature, noise): (f32, u64),
    ) -> Result<Self> {
        let mut drawn = drawn_chain(lattice, temperature, noise);
        let tried = worth_following::<M>(&drawn).min(room);
        let tokens = drawn[..tried].iter().map(Drawn::token);
        let tokens: Vec<u32> = [anchor].into_iter().chain(tokens).collect();
        // The last row tests the guess after it even if no row tries it: left
        // out for what it is, it would come less often.
        drawn.truncate(tried + 1);
        Ok(Self {
            tree: Tree::chain(tokens.len() as u32)?,
            tokens,
            drawn,
        })
    }
}

/// How many of `guesses`, the likeliest first, to try for the most tokens in
/// the same time.
fn worth_trying<M: TargetModel>(guesses: &[Guess]) -> usize {
    // The model's own next token comes whatever is tried.
    let mut tokens = 1.0;
    let mut best = (0, tokens / M::CYCLE_COSTS[0]);
    for (tried, (guess, cost)) in (1..).zip(guesses.iter().zip(&M::CYCLE_COSTS[1..])) {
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
fn worth_following<M: TargetModel>(chain: &[Drawn]) -> usize {
    let (mut tokens, mut chance) = (1.0, 1.0);
    let costs = M::CYCLE_COSTS.windows(2).map(|cost| cost[1] / cost[0]);
    let worth = |(drawn, dearer): &(&Drawn, f32)| {
        chance *= keep_chance(drawn.shares[drawn.place]);
        let before = tokens;
        tokens += chance;
        tokens > before * dearer && !M::STOP_TOKENS.contains(&drawn.token())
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
    use splash_model::ops::{CANDIDATES, PROPOSED};
    use splash_model::qwen4::dimensions::STOP_TOKENS;
    use splash_model::qwen4::graph::Model;

    use super::*;

    fn tried(chances: &[f32]) -> usize {
        let guess = |&chance| Guess {
            token: 0,
            chance,
            position: 0,
            spare: false,
        };
        let guesses: Vec<Guess> = chances.iter().map(guess).collect();
        worth_trying::<Model>(&guesses)
    }

    /// Position `p`'s candidate `c` is token `100 p + c`. The first two of the
    /// positions of `close` are alike and the others' first ones certain, each
    /// after the first of the position before.
    fn lattice(close: &[usize]) -> Lattice {
        let score = |p: usize, c| match c {
            0 => 0.0,
            1 if close.contains(&p) => 0.0,
            _ => -100.0,
        };
        let entries = (0..PROPOSED).flat_map(|p| (0..CANDIDATES).map(move |c| (p, c)));
        Lattice {
            tokens: entries.clone().map(|(p, c)| 100 * p + c).collect(),
            logits: entries.map(|(p, c)| score(p as usize, c)).collect(),
            edges: vec![0.0; (PROPOSED * CANDIDATES * CANDIDATES) as usize],
        }
    }

    fn greedy(close: &[usize], room: usize, spares: bool) -> (Vec<u32>, Tree) {
        let trial = Trial::greedy::<Model>(9, &lattice(close), room, spares).unwrap();
        assert!(trial.drawn.is_empty());
        (trial.tokens, trial.tree)
    }

    #[test]
    fn a_spare_is_tried_beside_a_guess_as_likely() {
        let (tokens, tree) = greedy(&[1], 7, true);
        assert_eq!(tokens, [9, 0, 101, 100, 200, 300, 400, 500]);
        assert_eq!(tree, Tree::after(&[0, 1, 1, 3, 4, 5, 6]).unwrap());
        let (tokens, tree) = greedy(&[0, 2], 7, true);
        assert_eq!(tokens, [9, 1, 0, 100, 201, 200, 300, 400]);
        assert_eq!(tree, Tree::after(&[0, 0, 2, 3, 3, 5, 6]).unwrap());
    }

    #[test]
    fn without_spares_or_doubts_the_guesses_are_a_chain() {
        let chain = [9, 0, 100, 200, 300, 400, 500, 600];
        assert_eq!(greedy(&[], 7, true).0, chain);
        let (tokens, tree) = greedy(&[1], 7, false);
        assert_eq!(tokens, chain);
        assert!(tree.is_chain());
    }

    #[test]
    fn no_more_is_tried_than_there_is_room_for() {
        assert_eq!(greedy(&[1], 0, true).0, [9]);
        let (tokens, tree) = greedy(&[1], 3, true);
        // The spare is as likely as what follows the best.
        assert_eq!(tokens, [9, 0, 101, 100]);
        assert_eq!(tree.rows(), 4);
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
        let chances = [0.08; 7];
        assert_eq!(tried(&chances[..1]), 0);
        assert_eq!(tried(&chances), 7);
    }

    fn worth_following(chain: &[Drawn]) -> usize {
        super::worth_following::<Model>(chain)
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
