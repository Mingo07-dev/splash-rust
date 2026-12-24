//! The walk through a proposal's candidates.

use std::iter;

use crate::ops::{CANDIDATES, Lattice};
use crate::reference::argmax;

/// How much less sure the candidates' scores are than they look: over 5600
/// guesses on the oracle texts, dividing them by this gives the shares that
/// make the best cuts of a chain.
const SPREAD: f32 = 1.8;

/// A token of a chain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Guess {
    pub token: u32,
    /// How likely the target keeps it and all before it.
    pub chance: f32,
}

/// The candidates that follow each other best from the block's first token,
/// one a position, up to the first of `stops`: past it nothing is kept, and
/// that it comes the target's row before it says too.
pub fn greedy_chain(lattice: &Lattice, stops: &[u32]) -> Vec<Guess> {
    let width = CANDIDATES as usize;
    let positions = lattice.tokens.chunks_exact(width);
    let scores = lattice.logits.chunks_exact(width);
    let tables = lattice.edges.chunks_exact(width * width);
    let mut positions = positions.zip(scores.zip(tables));
    let (mut previous, mut chance) = (0, 1.0);
    let chain = iter::from_fn(|| {
        let (tokens, (logits, edges)) = positions.next()?;
        let edges = &edges[previous * width..][..width];
        let scores: Vec<f32> = logits.iter().zip(edges).map(|(l, e)| l + e).collect();
        previous = argmax(&scores) as usize;
        chance *= share(&scores, scores[previous]);
        Some(Guess {
            token: tokens[previous],
            chance,
        })
    });
    chain
        .take_while(|guess| !stops.contains(&guess.token))
        .collect()
}

/// The share of `best`, the largest of `scores`, among them.
fn share(scores: &[f32], best: f32) -> f32 {
    let weights = scores.iter().map(|score| ((score - best) / SPREAD).exp());
    1.0 / weights.sum::<f32>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::PROPOSED;

    const WIDTH: usize = CANDIDATES as usize;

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

    fn tokens(lattice: &Lattice, stops: &[u32]) -> Vec<u32> {
        let chain = greedy_chain(lattice, stops);
        chain.iter().map(|guess| guess.token).collect()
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
    fn the_chain_ends_before_a_stop() {
        assert_eq!(tokens(&lattice(), &[200, 7]), [0, 100]);
        assert!(tokens(&lattice(), &[0]).is_empty());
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
        let chain = greedy_chain(&lattice, &[]);
        let chances: Vec<f32> = chain[..3].iter().map(|guess| guess.chance).collect();
        assert_eq!(chances, [0.5, 0.5, 0.5 / WIDTH as f32]);
    }
}
