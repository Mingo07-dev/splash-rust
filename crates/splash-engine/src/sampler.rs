//! Choosing the next token of one sequence.

use splash_metal::{Buffer, CommandGraph, Device};
use splash_model::Result;
use splash_model::ops::{LaneRows, MAX_BLOCK_ROWS, PENALTY_PROMPT, SamplingScratch, select};
use splash_model::sampling::{Random, Sampling};

/// A sequence's sampling, its random numbers and the tokens it has seen.
pub(crate) struct Sampler {
    sampling: Sampling,
    random: Random,
    scratch: SamplingScratch,
    /// Whether the prompt has been seen: what follows is output.
    prompted: bool,
}

impl Sampler {
    pub(crate) fn new(
        device: &Device,
        vocabulary: u32,
        sampling: Sampling,
        seed: u64,
    ) -> Result<Self> {
        Ok(Self {
            sampling,
            random: Random::new(seed),
            scratch: SamplingScratch::new(device, vocabulary, 1, MAX_BLOCK_ROWS)?,
            prompted: false,
        })
    }

    /// Whether the choices are the likeliest tokens, whatever came before.
    pub(crate) fn takes_the_likeliest(&self) -> bool {
        !self.sampling.samples() && !self.sampling.penalizes()
    }

    /// Takes in the tokens the next choice follows, the prompt first, and the
    /// random numbers it is made with. No selection may be running.
    pub(crate) fn follow(&mut self, tokens: &[u32]) -> Result<()> {
        if self.sampling.penalizes() {
            for &token in tokens {
                let word = self.scratch.penalties.view(token as usize * 4, 4)?;
                let seen = word.read::<u32>()?[0];
                word.write(&[match self.prompted {
                    false => seen | PENALTY_PROMPT,
                    // Stays below the prompt's bit: no output is that long.
                    true => seen + 1,
                }])?;
            }
        }
        if self.sampling.samples() {
            self.scratch.uniforms.write(&match self.prompted {
                false => self.random.first(),
                true => self.random.cycle(),
            })?;
        }
        self.prompted = true;
        Ok(())
    }

    /// Adds the choices from `rows` of `logits` to `graph`.
    pub(crate) fn select(
        &self,
        graph: &mut CommandGraph,
        device: &Device,
        logits: &Buffer,
        rows: LaneRows,
    ) -> Result<()> {
        let lanes = [(rows, self.sampling)];
        select(graph, device, logits, &lanes, &self.scratch)
    }

    /// The token chosen from row `row`, once its graph has run.
    pub(crate) fn token(&self, row: u32) -> Result<u32> {
        self.scratch.token(row)
    }
}

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests {
    use super::*;

    const VOCABULARY: usize = 5000;

    /// What `sampling` chooses after each of `fed`, from the same logits.
    fn choices(logits: &[f32], sampling: Sampling, seed: u64, fed: &[&[u32]]) -> Vec<u32> {
        let device = Device::new().unwrap();
        let mut sampler = Sampler::new(&device, VOCABULARY as u32, sampling, seed).unwrap();
        let mut choose = |tokens: &&[u32]| {
            let buffer = device.buffer_with(logits).unwrap();
            let mut graph = CommandGraph::new();
            sampler.follow(tokens).unwrap();
            let row = LaneRows { first: 0, rows: 1 };
            sampler.select(&mut graph, &device, &buffer, row).unwrap();
            device.run(&graph).unwrap();
            sampler.token(0).unwrap()
        };
        fed.iter().map(&mut choose).collect()
    }

    /// Tokens 1, 2 and 3 with these logits, the others with 0.
    fn three(logits: [f32; 3]) -> Vec<f32> {
        let mut row = vec![0.0; VOCABULARY];
        row[1..4].copy_from_slice(&logits);
        row
    }

    #[test]
    fn presence_and_frequency_count_the_output_alone() {
        let logits = three([4.0, 3.0, 2.2]);
        let presence = Sampling {
            presence: 1.5,
            ..Sampling::GREEDY
        };
        // The prompt's 1 costs nothing; then 1 falls to 2.5 and 2 to 1.5.
        let fed: [&[u32]; 4] = [&[1, 1], &[1], &[2], &[1]];
        assert_eq!(choices(&logits, presence, 0, &fed), [1, 2, 1, 1]);
        let frequency = Sampling {
            frequency: 0.75,
            ..Sampling::GREEDY
        };
        // 1 falls to 3.25, 2.5 and 1.75, as 2 to 2.25.
        let fed: [&[u32]; 5] = [&[1, 1], &[1], &[1], &[2], &[1]];
        assert_eq!(choices(&logits, frequency, 0, &fed), [1, 1, 2, 1, 2]);
    }

    #[test]
    fn repetition_counts_the_prompt_too() {
        let repetition = Sampling {
            repetition: 2.0,
            ..Sampling::GREEDY
        };
        let fed: [&[u32]; 3] = [&[1], &[2], &[3]];
        assert_eq!(
            choices(&three([4.0, 3.0, 2.2]), repetition, 0, &fed),
            [2, 3, 1]
        );
    }

    #[test]
    fn a_seed_draws_the_same_tokens_again() {
        let row: Vec<f32> = (0..VOCABULARY).map(|t| (t % 7) as f32 * 0.1).collect();
        let warm = Sampling {
            temperature: 1.0,
            ..Sampling::GREEDY
        };
        let fed: [&[u32]; 4] = [&[1, 2, 3], &[4], &[5], &[6]];
        let tokens = |seed| choices(&row, warm, seed, &fed);
        assert_eq!(tokens(3), tokens(3));
        assert_ne!(tokens(3), tokens(4));
    }
}
