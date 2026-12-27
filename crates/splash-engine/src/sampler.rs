//! Choosing the next token of one sequence.

use splash_metal::{Buffer, CommandGraph, Device};
use splash_model::Result;
use splash_model::ops::{
    Guesses, LaneRows, MAX_BLOCK_ROWS, PENALTY_PROMPT, SamplingScratch, Tree, verify,
};
use splash_model::sampling::{Random, Sampling};

/// A sequence's sampling, its random numbers and the tokens it has seen.
pub(crate) struct Sampler {
    sampling: Sampling,
    random: Random,
    /// What a draft of the next tokens draws them with.
    noise: u64,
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
            noise: 0,
            scratch: SamplingScratch::new(device, vocabulary, 1, MAX_BLOCK_ROWS)?,
            prompted: false,
        })
    }

    /// The temperature and noise that a draft of the next tokens draws them
    /// with, if they are drawn at all.
    pub(crate) fn draws(&self) -> Option<(f32, u64)> {
        let samples = self.sampling.samples();
        samples.then_some((self.sampling.temperature, self.noise))
    }

    /// Takes in the tokens the next choice follows, the prompt first, and the
    /// random numbers it is made with. No selection may be running.
    pub(crate) fn follow(&mut self, tokens: &[u32]) -> Result<()> {
        self.count(tokens)?;
        if self.sampling.samples() {
            let (uniforms, noise) = match self.prompted {
                false => (self.random.first(), 0),
                true => self.random.cycle(),
            };
            self.scratch.uniforms.write(&uniforms)?;
            self.noise = noise;
        }
        self.prompted = true;
        Ok(())
    }

    /// Takes in the start of a prompt that [`Self::follow`] gets the rest of.
    /// No selection may be running.
    pub(crate) fn recall(&mut self, tokens: &[u32]) -> Result<()> {
        self.count(tokens)
    }

    /// Counts `tokens` for the penalties of what comes after them.
    fn count(&self, tokens: &[u32]) -> Result<()> {
        if !self.sampling.penalizes() {
            return Ok(());
        }
        for &token in tokens {
            let word = self.scratch.penalties.view(token as usize * 4, 4)?;
            let seen = word.read::<u32>()?[0];
            word.write(&[match self.prompted {
                false => seen | PENALTY_PROMPT,
                // Stays below the prompt's bit: no output is that long.
                true => seen + 1,
            }])?;
        }
        Ok(())
    }

    /// Adds the choices from `rows` of `logits`, which follow `guesses` if any,
    /// to `graph`.
    pub(crate) fn select(
        &self,
        graph: &mut CommandGraph,
        device: &Device,
        logits: &Buffer,
        rows: LaneRows,
        guesses: Option<Guesses>,
    ) -> Result<()> {
        let (lanes, guesses) = ([(rows, self.sampling)], guesses.as_slice());
        verify(graph, device, logits, &lanes, guesses, &self.scratch)
    }

    /// The token chosen from row `row`, once its graph has run.
    pub(crate) fn token(&self, row: u32) -> Result<u32> {
        self.scratch.token(row)
    }

    /// The tokens chosen after the rows of `tree`, one of `tokens` each, from
    /// the first on as long as a row follows with the one chosen, and the path
    /// of these rows. All but the last are taken in with it.
    pub(crate) fn accept(&self, tokens: &[u32], tree: &Tree) -> Result<(Vec<u32>, u32)> {
        let (mut chosen, mut row) = (Vec::with_capacity(tokens.len()), 0);
        loop {
            let token = self.token(row)?;
            chosen.push(token);
            // The rows after this one were guesses: is one what was chosen?
            match tree.after_row(row).find(|&r| tokens[r as usize] == token) {
                Some(right) => row = right,
                None => break,
            }
        }
        self.count(&chosen[..chosen.len() - 1])?;
        Ok((chosen, tree.path(row)))
    }
}

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests {
    use splash_model::ops::{CANDIDATES, Lattice, PROPOSED};
    use splash_model::qwen4::graph::Model;

    use super::*;
    use crate::speculation::Trial;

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
            sampler
                .select(&mut graph, &device, &buffer, row, None)
                .unwrap();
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

    /// Tokens the drafted runs below choose among.
    const LIVE: usize = 13;

    /// How likely each comes after `from`: token 1 after 0 as often as
    /// `sure`, else token 0 as often as `favoured`, and the rest alike.
    fn shares(from: u32, [sure, favoured]: [f32; 2]) -> [f32; LIVE] {
        let (favourite, share) = match from {
            0 => (1, sure),
            _ => (0, favoured),
        };
        let mut shares = [(1.0 - share) / (LIVE - 1) as f32; LIVE];
        shares[favourite] = share;
        shares
    }

    /// The target, and a draft that has it wrong. It is worth trying what the
    /// draft favours; of the rest, which it draws half of the time, nothing.
    const TARGET: [f32; 2] = [0.9, 0.3];
    const DRAFT: [f32; 2] = [0.97, 0.5];

    /// What the draft proposes after `anchor`: at every position the same
    /// candidates, the last of them out of the question.
    fn lattice(anchor: u32) -> Lattice {
        let row = |from: u32| {
            let mut row = [-60.0; CANDIDATES as usize];
            row[..LIVE].copy_from_slice(&shares(from, DRAFT).map(f32::ln));
            row
        };
        let table =
            |p| (0..CANDIDATES).flat_map(move |from| row(if p == 0 { anchor } else { from }));
        Lattice {
            tokens: (0..PROPOSED).flat_map(|_| 0..CANDIDATES).collect(),
            logits: vec![0.0; (PROPOSED * CANDIDATES) as usize],
            edges: (0..PROPOSED).flat_map(table).collect(),
        }
    }

    #[test]
    fn cycles_with_a_draft_leave_the_distribution_as_it_is() {
        const LENGTH: usize = 3;
        const RUNS: usize = 4000;
        /// Token 0, token 1 and all others.
        const KINDS: usize = 3;
        let warm = Sampling {
            temperature: 1.0,
            ..Sampling::GREEDY
        };
        let device = Device::new().unwrap();
        let mut sampler = Sampler::new(&device, VOCABULARY as u32, warm, 101).unwrap();
        sampler.follow(&[0]).unwrap();
        let rows = MAX_BLOCK_ROWS as usize;
        let logits = device
            .buffer_with(&vec![f32::NEG_INFINITY; rows * VOCABULARY])
            .unwrap();
        // The next tokens after `anchor`, in one cycle.
        let mut cycle = |anchor: u32| {
            sampler.follow(&[anchor]).unwrap();
            let draws = sampler.draws().unwrap();
            let trial = Trial::drawn::<Model>(anchor, &lattice(anchor), 6, draws).unwrap();
            for (row, &token) in trial.tokens.iter().enumerate() {
                let live = logits.view(row * VOCABULARY * 4, LIVE * 4).unwrap();
                live.write(&shares(token, TARGET).map(f32::ln)).unwrap();
            }
            let rows = trial.tokens.len() as u32;
            let rows = LaneRows { first: 0, rows };
            let guesses = Guesses {
                tokens: &trial.tokens,
                tree: &trial.tree,
                drawn: &trial.drawn,
            };
            let mut graph = CommandGraph::new();
            sampler
                .select(&mut graph, &device, &logits, rows, Some(guesses))
                .unwrap();
            device.run(&graph).unwrap();
            sampler.accept(&trial.tokens, &trial.tree).unwrap().0
        };
        let (mut counts, mut cycles) = ([0u32; KINDS.pow(LENGTH as u32)], 0);
        for _ in 0..RUNS {
            let mut run = vec![0];
            while run.len() <= LENGTH {
                run.extend(cycle(run[run.len() - 1]));
                cycles += 1;
            }
            let cell = |cell, &token: &u32| cell * KINDS + (token as usize).min(KINDS - 1);
            counts[run[1..=LENGTH].iter().fold(0, cell)] += 1;
        }
        let share = |from: usize, to: usize| {
            let shares = shares(from as u32, TARGET);
            match to {
                2 => shares[2..].iter().sum::<f32>(),
                _ => shares[to],
            }
        };
        let expected = |mut cell: usize| {
            let mut run = [0; LENGTH + 1];
            for kind in run[1..].iter_mut().rev() {
                *kind = cell % KINDS;
                cell /= KINDS;
            }
            let shares = run.windows(2).map(|pair| share(pair[0], pair[1]));
            f64::from(shares.product::<f32>()) * RUNS as f64
        };
        let cells = counts.iter().enumerate();
        let cells = cells.map(|(cell, &count)| (expected(cell), f64::from(count)));
        // Those hardly ever seen count together.
        let (often, rare): (Vec<_>, Vec<_>) = cells.partition(|cell| cell.0 >= 5.0);
        let rare = rare.iter().fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
        let squares = often.iter().chain([&rare]);
        let chi_square: f64 = squares.map(|(e, count)| (count - e).powi(2) / e).sum();
        println!("chi-square {chi_square:.1} of {RUNS} runs in {cycles} cycles");
        assert_eq!(often.len(), 18);
        // One in a thousand for eighteen degrees of freedom.
        assert!(chi_square < 42.31, "chi-square {chi_square}");
    }

    #[test]
    fn accepted_guesses_count_for_the_penalties() {
        let frequency = Sampling {
            frequency: 0.75,
            ..Sampling::GREEDY
        };
        let device = Device::new().unwrap();
        let mut sampler = Sampler::new(&device, VOCABULARY as u32, frequency, 0).unwrap();
        let mut choose = |fed: &[u32], tokens: &[u32], parents: &[u32]| {
            let logits = three([4.0, 3.0, 2.2]).repeat(tokens.len());
            let logits = device.buffer_with(&logits).unwrap();
            let rows = tokens.len() as u32;
            let tree = &Tree::after(parents).unwrap();
            let guesses = Guesses {
                tokens,
                tree,
                drawn: &[],
            };
            let mut graph = CommandGraph::new();
            sampler.follow(fed).unwrap();
            let rows = LaneRows { first: 0, rows };
            sampler
                .select(&mut graph, &device, &logits, rows, Some(guesses))
                .unwrap();
            device.run(&graph).unwrap();
            sampler.accept(tokens, tree).unwrap()
        };
        assert_eq!(choose(&[9], &[9], &[]), (vec![1], 0b1));
        // As one at a time: 1, 1, 2, 1, 2 and then 3, at 2.2 above 1.75 and 1.5.
        let accepted = choose(&[1], &[1, 1, 2, 3, 1], &[0, 1, 2, 3]);
        assert_eq!(accepted, (vec![1, 2, 1], 0b111));
        // The last two after the 2 alone, not after the 3 beside it.
        let accepted = choose(&[1], &[1, 3, 2, 1, 3], &[0, 0, 2, 2]);
        assert_eq!(accepted, (vec![2, 3, 1], 0b10101));
    }
}
