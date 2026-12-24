//! Decoding of one sequence: its prompt, then a token a step.

use splash_metal::{CommandGraph, Device, Running, SubmitOptions};
use splash_model::Result;
use splash_model::ops::{MAX_BLOCK_ROWS, MAX_PROMPT_ROWS};
use splash_model::qwen4::graph::{Model, Scratch, States};
use splash_model::sampling::Sampling;

use crate::sampler::Sampler;

/// Rows of a prompt's steps, as upstream's: another size rounds otherwise, and
/// smaller ones are slower (670 tokens/s with 512 rows, 740 with 2048).
const PROMPT_ROWS: u32 = MAX_PROMPT_ROWS;

/// Why a generation ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// The model picked a stop token, which is not emitted.
    Stop,
    /// It emitted as many tokens as allowed.
    Length,
}

/// A sequence that takes tokens and chooses the next one.
pub struct Sequence<'a> {
    device: &'a Device,
    model: &'a Model<'a>,
    scratch: Scratch,
    states: States,
    sampler: Sampler,
}

impl<'a> Sequence<'a> {
    /// An empty greedy sequence with room for `tokens` tokens.
    pub fn new(device: &'a Device, model: &'a Model<'a>, tokens: u32) -> Result<Self> {
        Ok(Self {
            device,
            model,
            scratch: model.scratch(device, 1, tokens.clamp(MAX_BLOCK_ROWS, PROMPT_ROWS), tokens)?,
            states: States::new(device, &model.dims, 1, tokens)?,
            sampler: Sampler::new(device, model.dims.vocabulary, Sampling::GREEDY, 0)?,
        })
    }

    /// The sequence, still empty, choosing its tokens as `sampling` asks; the
    /// same `seed` draws the same ones.
    pub fn with_sampling(mut self, sampling: Sampling, seed: u64) -> Result<Self> {
        self.sampler = Sampler::new(self.device, self.model.dims.vocabulary, sampling, seed)?;
        Ok(self)
    }

    /// Appends `tokens`, the first time the prompt and then output, and returns
    /// the token chosen after them. Many take a prompt's steps, but only before
    /// the first decode step. After an error the sequence is of no more use.
    ///
    /// # Panics
    ///
    /// If `tokens` is empty.
    pub fn feed(&mut self, tokens: &[u32]) -> Result<u32> {
        assert!(!tokens.is_empty(), "no tokens to feed");
        self.sampler.follow(tokens)?;
        if tokens.len() > 1 && self.states.takes_prompt(0) {
            // Each step is started while the one before it runs, so the GPU
            // does not wait for the host in between.
            let mut running: Option<Running> = None;
            let mut steps = tokens.chunks(PROMPT_ROWS as usize).peekable();
            while let Some(tokens) = steps.next() {
                let next = self.start_prompt(tokens, steps.peek().is_none())?;
                if let Some(before) = running.replace(next) {
                    before.wait()?;
                }
            }
            if let Some(step) = running {
                step.wait()?;
            }
            // A prompt's step leaves the logits of its last row alone.
            return self.sampler.token(0);
        }
        let mut steps = tokens.chunks(MAX_BLOCK_ROWS as usize).peekable();
        let mut row = 0;
        while let Some(tokens) = steps.next() {
            row = tokens.len() as u32 - 1;
            let choice = steps.peek().is_none().then_some(row);
            self.step(tokens, choice)?;
        }
        self.sampler.token(row)
    }

    /// Starts a step of a prompt; the `last` one chooses the next token.
    fn start_prompt(&mut self, tokens: &[u32], last: bool) -> Result<Running> {
        let (device, states) = (self.device, &mut self.states);
        let step = self.model.prompt(device, states, 0, tokens)?;
        let mut graph = CommandGraph::new();
        self.model.decode(&mut graph, &step, &self.scratch)?;
        if last {
            self.sampler
                .select(&mut graph, device, &self.scratch.logits, 0)?;
        }
        let running = device.start(graph, SubmitOptions::default())?;
        states.keep_prompt(&step);
        Ok(running)
    }

    /// Runs a decode step, and chooses the next token after row `choice`.
    fn step(&mut self, tokens: &[u32], choice: Option<u32>) -> Result<()> {
        let (device, states) = (self.device, &mut self.states);
        let step = self.model.step(device, states, &[0], &[tokens])?;
        let mut graph = CommandGraph::new();
        self.model.decode(&mut graph, &step, &self.scratch)?;
        // Every row is kept, so its keys can move in the same command.
        let path = (1 << tokens.len()) - 1;
        states.accept(device, &mut graph, &step, &[path])?;
        if let Some(row) = choice {
            self.sampler
                .select(&mut graph, device, &self.scratch.logits, row)?;
        }
        device.run(&graph)?;
        Ok(())
    }
}

/// Emits up to `most` tokens after `prompt`, until one of `stops`. `feed`
/// appends tokens to a sequence and returns the next one.
pub fn generate<E>(
    prompt: &[u32],
    most: usize,
    stops: &[u32],
    mut feed: impl FnMut(&[u32]) -> std::result::Result<u32, E>,
    mut emit: impl FnMut(u32),
) -> std::result::Result<Finish, E> {
    if most == 0 {
        return Ok(Finish::Length);
    }
    let mut next = feed(prompt)?;
    for emitted in 1.. {
        if stops.contains(&next) {
            return Ok(Finish::Stop);
        }
        emit(next);
        if emitted == most {
            break;
        }
        next = feed(&[next])?;
    }
    Ok(Finish::Length)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Generates after a prompt of 7 and 8 with a model that counts on: what
    /// it emitted, what it was fed, and why it ended.
    fn count_on(most: usize, stops: &[u32]) -> (Vec<u32>, Vec<Vec<u32>>, Finish) {
        let (mut emitted, mut fed) = (Vec::new(), Vec::new());
        let feed = |tokens: &[u32]| {
            fed.push(tokens.to_vec());
            Ok::<_, ()>(tokens[tokens.len() - 1] + 1)
        };
        let finish = generate(&[7, 8], most, stops, feed, |t| emitted.push(t)).unwrap();
        (emitted, fed, finish)
    }

    #[test]
    fn feeds_the_prompt_then_each_token_but_the_last() {
        let (emitted, fed, finish) = count_on(3, &[]);
        assert_eq!(emitted, [9, 10, 11]);
        assert_eq!(fed, [vec![7, 8], vec![9], vec![10]]);
        assert_eq!(finish, Finish::Length);
    }

    #[test]
    fn a_stop_token_ends_it_unseen() {
        assert_eq!(count_on(9, &[3, 11]).0, [9, 10]);
        assert_eq!(count_on(9, &[3, 11]).2, Finish::Stop);
        assert_eq!(count_on(9, &[9]).0, []);
    }

    #[test]
    fn no_tokens_need_no_model() {
        assert_eq!(count_on(0, &[]), (vec![], vec![], Finish::Length));
    }

    #[test]
    fn a_failed_step_is_returned() {
        let failed = generate(&[1], 2, &[], |_| Err("step"), |_| ());
        assert_eq!(failed, Err("step"));
    }
}
