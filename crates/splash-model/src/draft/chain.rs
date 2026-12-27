//! The walk through a proposal's candidates.
//!
//! The draws are translated from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/metal/kernels/decode/sampling.metal (Apache-2.0; see NOTICE).
//! Changes: on the CPU, and one token a row instead of a tree's children.

use std::array;

use crate::ops::{CANDIDATES, Drawn, Lattice};
use crate::reference::argmax;
use crate::sampling::{SPLITMIX_STEP, splitmix};

const WIDTH: usize = CANDIDATES as usize;

/// How much less sure the candidates' scores are than they look: over 5600
/// guesses of M6's draft on the oracle texts, dividing them by this gives the
/// shares that make the best cuts of a chain. So it does over as many of Muse
/// Glimmer's.
const SPREAD: f32 = 1.8;

/// A token that may come.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Guess {
    pub token: u32,
    /// How likely the target takes it and all before it.
    pub chance: f32,
    /// Its position, from 0. It follows the best guess of each one before.
    pub position: usize,
    /// Whether it is only the next best of its position: none follows it.
    pub spare: bool,
}

/// The candidates that follow each other best from the block's first token,
/// one a position, each before the next best that could have come in its place.
/// None is of `stops`, or follows one: nothing is kept past a stop, and that it
/// comes the target's row before it says too.
pub fn greedy_guesses(lattice: &Lattice, stops: &[u32]) -> Vec<Guess> {
    let (mut chance, mut position) = (1.0, 0);
    let positions = walk(lattice, |tokens, scores| {
        let shares = shares(scores, SPREAD);
        let best = argmax(scores) as usize;
        let mut others = *scores;
        others[best] = f32::NEG_INFINITY;
        let guess = |place: usize, spare| Guess {
            token: tokens[place],
            chance: chance * shares[place],
            position,
            spare,
        };
        let guesses = [guess(best, false), guess(argmax(&others) as usize, true)];
        chance = guesses[0].chance;
        position += 1;
        (best, guesses)
    });
    let mut kept = Vec::new();
    for guesses in positions {
        kept.extend(guesses.iter().filter(|guess| !stops.contains(&guess.token)));
        if stops.contains(&guesses[0].token) {
            break;
        }
    }
    kept
}

/// A token a position, each drawn from the candidates as they follow the one
/// before at `temperature`. The same `noise` draws the same ones.
pub fn drawn_chain(lattice: &Lattice, temperature: f32, noise: u64) -> Vec<Drawn> {
    let mut key = noise;
    let chain = walk(lattice, |tokens, scores| {
        let shares = shares(scores, temperature);
        // The largest of the logarithms with a Gumbel each is a draw.
        let keys = array::from_fn::<f32, WIDTH, _>(|c| shares[c].ln() + gumbel(key, tokens[c]));
        let drawn = Drawn {
            candidates: *tokens,
            shares,
            place: argmax(&keys) as usize,
        };
        key = splitmix(key.wrapping_add(token_step(SPLITMIX_STEP, drawn.token())));
        (drawn.place, drawn)
    });
    chain.collect()
}

/// What `take` makes of each position's tokens and of their scores after the
/// candidate taken before, whose place it returns too.
fn walk<T>(
    lattice: &Lattice,
    mut take: impl FnMut(&[u32; WIDTH], &[f32; WIDTH]) -> (usize, T),
) -> impl Iterator<Item = T> {
    let (tokens, _) = lattice.tokens.as_chunks::<WIDTH>();
    let (logits, _) = lattice.logits.as_chunks::<WIDTH>();
    let (edges, _) = lattice.edges.as_chunks::<WIDTH>();
    let (tables, _) = edges.as_chunks::<WIDTH>();
    let mut previous = 0;
    let positions = tokens.iter().zip(logits.iter().zip(tables));
    positions.map(move |(tokens, (logits, table))| {
        let scores = array::from_fn(|c| logits[c] + table[previous][c]);
        let (place, taken) = take(tokens, &scores);
        previous = place;
        taken
    })
}

/// The share of each of `scores`, divided by `spread`, among them.
fn shares(scores: &[f32; WIDTH], spread: f32) -> [f32; WIDTH] {
    let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights = scores.map(|score| ((score - best) / spread).exp());
    let total: f32 = weights.iter().sum();
    weights.map(|weight| weight / total)
}

/// The standard Gumbel of `token` under a row's `key`, of a uniform of 23
/// bits: with 24 the largest would round to 1.
fn gumbel(key: u64, token: u32) -> f32 {
    let bits = splitmix(key ^ token_step(0xD1B5_4A32_D192_ED03, token)) >> 41;
    let uniform = (bits as f32 + 0.5) / (1 << 23) as f32;
    -(-uniform.ln()).ln()
}

fn token_step(step: u64, token: u32) -> u64 {
    step.wrapping_mul(u64::from(token) + 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::PROPOSED;

    /// Position `p`'s candidate `c` is token `100 p + c`, the first one best.
    fn lattice() -> Lattice {
        let positions = 0..PROPOSED;
        let entries = positions.flat_map(|p| (0..CANDIDATES).map(move |c| (p, c)));
        Lattice {
            tokens: entries.clone().map(|(p, c)| 100 * p + c).collect(),
            logits: entries.map(|(_, c)| -(c as f32)).collect(),
            edges: vec![0.0; PROPOSED as usize * WIDTH * WIDTH],
        }
    }

    /// The best guesses' tokens.
    fn tokens(lattice: &Lattice, stops: &[u32]) -> Vec<u32> {
        let guesses = greedy_guesses(lattice, stops);
        let best = guesses.iter().filter(|guess| !guess.spare);
        best.map(|guess| guess.token).collect()
    }

    #[test]
    fn without_edges_the_best_logits_are_taken() {
        let chain = tokens(&lattice(), &[]);
        assert_eq!(chain, [0, 100, 200, 300, 400, 500, 600]);
    }

    #[test]
    fn an_edge_counts_only_from_the_candidate_taken_before() {
        let mut lattice = lattice();
        let edge = |p: usize, from: usize, to: usize| (p * WIDTH + from) * WIDTH + to;
        lattice.edges[edge(1, 0, 3)] = 4.0;
        lattice.edges[edge(2, 3, 5)] = 6.0;
        lattice.edges[edge(3, 0, 7)] = 9.0;
        // Equal scores: the better logit.
        lattice.edges[edge(4, 0, 1)] = 1.0;
        let chain = tokens(&lattice, &[]);
        assert_eq!(chain, [0, 103, 205, 300, 400, 500, 600]);
    }

    #[test]
    fn beside_each_best_guess_is_the_next_best() {
        let mut lattice = lattice();
        // After the first position's best, not after its spare.
        lattice.edges[WIDTH * WIDTH + 4] = 3.5;
        lattice.edges[(WIDTH + 1) * WIDTH + 9] = 20.0;
        let guesses = greedy_guesses(&lattice, &[]);
        let listed = |guess: &Guess| (guess.position, guess.token, guess.spare);
        let first: Vec<_> = guesses.iter().take(4).map(listed).collect();
        let want = [(0, 0, false), (0, 1, true), (1, 100, false), (1, 104, true)];
        assert_eq!(first, want);
        assert_eq!(guesses.len(), 2 * PROPOSED as usize);
        let ratio = guesses[3].chance / guesses[2].chance;
        assert!((ratio - (-0.5f32 / SPREAD).exp()).abs() < 1e-6);
    }

    #[test]
    fn nothing_follows_a_stop() {
        assert_eq!(tokens(&lattice(), &[200, 7]), [0, 100]);
        assert!(tokens(&lattice(), &[0]).is_empty());
        // What may come in place of a stop is still a guess, a stop never.
        let guesses = greedy_guesses(&lattice(), &[100, 1]);
        let kept: Vec<_> = guesses.iter().map(|guess| guess.token).collect();
        assert_eq!(kept, [0, 101]);
    }

    #[test]
    fn a_chance_is_that_of_the_whole_chain_so_far() {
        let mut lattice = lattice();
        // Position 0: two candidates alike, the others out of the question.
        lattice.logits[..WIDTH].fill(-1e3);
        lattice.logits[..2].fill(0.0);
        // Position 1: the first certain.
        lattice.logits[WIDTH..2 * WIDTH].fill(-1e3);
        lattice.logits[WIDTH] = 0.0;
        // Position 2: all alike.
        lattice.logits[2 * WIDTH..3 * WIDTH].fill(0.0);
        let guesses = greedy_guesses(&lattice, &[]);
        let chances: Vec<f32> = guesses[..6].iter().map(|guess| guess.chance).collect();
        let last = 0.5 / WIDTH as f32;
        assert_eq!(chances, [0.5, 0.5, 0.5, 0.0, last, last]);
    }

    /// How often each place of position `p` is drawn over many noises, when
    /// `after` was drawn before it.
    fn counts(lattice: &Lattice, temperature: f32, p: usize, after: usize) -> [f64; WIDTH] {
        let mut counts = [0.0; WIDTH];
        for noise in 0..40_000 {
            let chain = drawn_chain(lattice, temperature, splitmix(noise));
            if p == 0 || chain[p - 1].place == after {
                counts[chain[p].place] += 1.0;
            }
        }
        let total: f64 = counts.iter().sum();
        counts.map(|count| count / total)
    }

    #[test]
    fn tokens_are_drawn_by_their_shares() {
        let mut lattice = lattice();
        // After its second candidate, position 1 favours its last.
        lattice.edges[(WIDTH + 1) * WIDTH + WIDTH - 1] = 16.0;
        let chain = drawn_chain(&lattice, 0.8, 5);
        assert_eq!(chain.len(), PROPOSED as usize);
        let first = &chain[0];
        assert_eq!(first.candidates[..3], [0, 1, 2]);
        let ratio = first.shares[1] / first.shares[0];
        assert!((ratio - (-1.0f32 / 0.8).exp()).abs() < 1e-6);
        for (p, after) in [(0, 0), (1, 1), (1, 0)] {
            let scores = array::from_fn(|c| {
                let edge = lattice.edges[(p * WIDTH + after) * WIDTH + c];
                lattice.logits[p * WIDTH + c] + edge
            });
            let want = shares(&scores, 0.8);
            let got = counts(&lattice, 0.8, p, after);
            for (got, want) in got.iter().zip(want) {
                assert!((got - f64::from(want)).abs() < 0.015, "{got} for {want}");
            }
        }
    }

    #[test]
    fn a_noise_draws_the_same_chain_again() {
        let places = |noise| {
            let chain = drawn_chain(&lattice(), 1.0, noise);
            chain.iter().map(|drawn| drawn.place).collect::<Vec<_>>()
        };
        assert_eq!(places(3), places(3));
        assert_ne!(places(3), places(4));
        // As cold as can be, the draws are the likeliest tokens.
        let cold = drawn_chain(&lattice(), 1e-3, 9);
        assert!(cold.iter().all(|drawn| drawn.place == 0));
    }
}
