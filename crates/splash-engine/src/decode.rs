//! Decoding of one sequence: its prompt, then a step for each token, or for a
//! few with a draft that guesses them.

use std::ops::ControlFlow;

use splash_metal::{CommandGraph, Device, Running, SubmitOptions};
use splash_model::draft::Draft;
use splash_model::ops::{LaneRows, MAX_BLOCK_ROWS, MAX_LANES, MAX_PROMPT_ROWS};
use splash_model::qwen4::graph::{Model, Scratch, States, Step};
use splash_model::sampling::Sampling;
use splash_model::selection::RowMode;
use splash_model::{ModelError, Result};

use crate::sampler::Sampler;
use crate::speculation::Speculation;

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
    /// The caller ended it.
    Cancelled,
}

/// A sequence that takes tokens and chooses the next ones.
pub struct Sequence<'a> {
    device: &'a Device,
    model: &'a Model<'a>,
    scratch: Scratch,
    states: States,
    sampler: Sampler,
    /// Tokens it has room for.
    room: u32,
    /// The last decode step and how many of its rows count: the next graph
    /// puts them in the states.
    stepped: Option<(Step, u32)>,
    /// The draft a restart takes up again.
    draft: Option<&'a Draft>,
    speculation: Option<Speculation<'a>>,
}

impl<'a> Sequence<'a> {
    /// An empty greedy sequence with room for `tokens` tokens.
    pub fn new(device: &'a Device, model: &'a Model<'a>, tokens: u32) -> Result<Self> {
        Ok(Self {
            device,
            model,
            scratch: model.scratch(device, 1, step_rows(tokens), tokens)?,
            states: States::new(device, &model.dims, 1, tokens)?,
            sampler: Sampler::new(device, model.dims.vocabulary, Sampling::GREEDY, 0)?,
            room: tokens,
            stepped: None,
            draft: None,
            speculation: None,
        })
    }

    /// The sequence, still empty, choosing its tokens as `sampling` asks; the
    /// same `seed` draws the same ones.
    pub fn with_sampling(mut self, sampling: Sampling, seed: u64) -> Result<Self> {
        self.sampler = Sampler::new(self.device, self.model.dims.vocabulary, sampling, seed)?;
        Ok(self)
    }

    /// The sequence, still empty, trying the tokens `draft` proposes several a
    /// step. They are those it would choose without if the model's rows are
    /// [`RowMode::Independent`].
    pub fn with_draft(mut self, draft: &'a Draft) -> Result<Self> {
        let rows = step_rows(self.room);
        let layers = &draft.dims.captured_layers;
        self.scratch = self
            .model
            .capturing(self.device, self.scratch, layers, rows)?;
        self.draft = Some(draft);
        self.speculation = Some(Speculation::new(self.device, self.model, draft, rows)?);
        Ok(self)
    }

    /// Empties the sequence, whatever became of it, to choose the next tokens
    /// as a new one with this `sampling` and `seed` would. It keeps its room
    /// and its draft.
    pub fn restart(&mut self, sampling: Sampling, seed: u64) -> Result<()> {
        let (device, model, rows) = (self.device, self.model, step_rows(self.room));
        self.stepped = None;
        self.states.reset()?;
        self.sampler = Sampler::new(device, model.dims.vocabulary, sampling, seed)?;
        let speculation = |draft| Speculation::new(device, model, draft, rows);
        self.speculation = self.draft.map(speculation).transpose()?;
        Ok(())
    }

    /// Chooses the tokens without the draft until the next restart.
    pub fn set_draft_aside(&mut self) {
        self.speculation = None;
    }

    /// Appends `tokens`, the first time the prompt and then output, and returns
    /// the tokens chosen after them, one or with a draft a few: all but the
    /// last are appended already, and that one goes in the next call. Many take
    /// a prompt's steps, but only before the first decode step. After an error
    /// the sequence is of no use until a [`Self::restart`].
    ///
    /// # Panics
    ///
    /// If `tokens` is empty.
    pub fn feed(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        self.feed_unless(tokens, &|| false)
    }

    /// As [`Self::feed`], but a prompt, whose steps may take minutes, is given
    /// up before the first step that finds it `cancelled`. It then returns no
    /// tokens, and the sequence is of no use until a [`Self::restart`].
    ///
    /// # Panics
    ///
    /// If `tokens` is empty.
    pub fn feed_unless(
        &mut self,
        tokens: &[u32],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<u32>> {
        assert!(!tokens.is_empty(), "no tokens to feed");
        self.sampler.follow(tokens)?;
        if tokens.len() > 1 && self.states.takes_prompt(0) {
            return self.prompt(tokens, cancelled);
        }
        if let ([anchor], Some(_)) = (tokens, &self.speculation) {
            return self.speculate(*anchor);
        }
        let most = match self.model.mode {
            RowMode::Shared => MAX_BLOCK_ROWS as usize,
            RowMode::Independent => MAX_LANES,
        };
        let mut steps = tokens.chunks(most).peekable();
        let mut last = 0;
        while let Some(tokens) = steps.next() {
            last = tokens.len() as u32 - 1;
            let choice = LaneRows {
                first: last,
                rows: 1,
            };
            self.step(tokens, steps.peek().is_none().then_some(choice))?;
        }
        Ok(vec![self.sampler.token(last)?])
    }

    /// Takes in a prompt, and chooses the token after it: none if it is
    /// `cancelled` before.
    fn prompt(&mut self, tokens: &[u32], cancelled: &dyn Fn() -> bool) -> Result<Vec<u32>> {
        // Each step is started while the one before it runs, so the GPU does
        // not wait for the host in between.
        let mut running: Option<Running> = None;
        let mut left = tokens.len();
        for tokens in tokens.chunks(PROMPT_ROWS as usize) {
            if cancelled() {
                // The step still running is waited for as it is dropped.
                return Ok(Vec::new());
            }
            left -= tokens.len();
            let next = self.start_prompt(tokens, left)?;
            if let Some(before) = running.replace(next) {
                before.wait()?;
            }
        }
        if let Some(step) = running {
            step.wait()?;
        }
        // A prompt's step leaves the logits of its last row alone.
        Ok(vec![self.sampler.token(0)?])
    }

    /// Starts a step of a prompt with `left` tokens after its own; the last one
    /// chooses the next token.
    fn start_prompt(&mut self, tokens: &[u32], left: usize) -> Result<Running> {
        let (device, states) = (self.device, &mut self.states);
        let mut step = self.model.prompt(device, states, 0, tokens)?;
        let mut speculation = self.speculation.as_mut();
        speculation = speculation.filter(|_| Speculation::reads_back(left));
        step.captured = speculation.is_some();
        let mut graph = CommandGraph::new();
        self.model.decode(&mut graph, &step, &self.scratch)?;
        if let Some(speculation) = speculation {
            let rows = tokens.len() as u32;
            speculation.follow(&mut graph, device, &self.scratch, &step, rows)?;
        }
        if left == 0 {
            let row = LaneRows { first: 0, rows: 1 };
            self.sampler
                .select(&mut graph, device, &self.scratch.logits, row)?;
        }
        let running = device.start(graph, SubmitOptions::default())?;
        states.keep_prompt(&step);
        Ok(running)
    }

    /// Runs a decode step, all of whose rows count unless [`Self::stepped`] is
    /// told otherwise, and chooses the tokens after the rows `choice`.
    fn step(&mut self, tokens: &[u32], choice: Option<LaneRows>) -> Result<()> {
        let mut graph = CommandGraph::new();
        self.commit(&mut graph)?;
        let (device, states) = (self.device, &mut self.states);
        let step = self.model.step(device, states, &[0], &[tokens])?;
        self.model.decode(&mut graph, &step, &self.scratch)?;
        if let Some(rows) = choice {
            self.sampler
                .select(&mut graph, device, &self.scratch.logits, rows)?;
        }
        device.run(&graph)?;
        self.stepped = Some((step, tokens.len() as u32));
        Ok(())
    }

    /// Puts what counts of the last decode step in the states, and in what the
    /// draft reads.
    fn commit(&mut self, graph: &mut CommandGraph) -> Result<()> {
        let Some((step, rows)) = self.stepped.take() else {
            return Ok(());
        };
        let path = (1 << rows) - 1;
        self.states.accept(self.device, graph, &step, &[path])?;
        match &mut self.speculation {
            Some(draft) => draft.follow(graph, self.device, &self.scratch, &step, rows),
            None => Ok(()),
        }
    }

    /// Appends `anchor` and what the draft guesses right of the tokens after
    /// it; returns these and the one the model chooses next.
    fn speculate(&mut self, anchor: u32) -> Result<Vec<u32>> {
        if !self.sampler.takes_the_likeliest() {
            let why = "a draft with sampling or penalties";
            return Err(ModelError::Unsupported(why.into()));
        }
        let mut graph = CommandGraph::new();
        self.commit(&mut graph)?;
        let room = self.room.saturating_sub(self.states.kv.committed(0) + 1);
        let Some(speculation) = &self.speculation else {
            return Err(ModelError::Unsupported("a guess without a draft".into()));
        };
        let mut tokens = vec![anchor];
        tokens.extend(speculation.guess(graph, self.device, self.model, anchor)?);
        tokens.truncate(1 + room as usize);
        let rows = tokens.len() as u32;
        self.step(&tokens, Some(LaneRows { first: 0, rows }))?;
        let mut chosen = Vec::with_capacity(tokens.len());
        for row in 0..rows {
            chosen.push(self.sampler.token(row)?);
            // The next row was a guess: is it what the model chose here?
            if tokens.get(row as usize + 1) != chosen.last() {
                break;
            }
        }
        if let Some((_, rows)) = &mut self.stepped {
            *rows = chosen.len() as u32;
        }
        Ok(chosen)
    }
}

/// Rows of the largest step of a sequence with room for `tokens` tokens.
fn step_rows(tokens: u32) -> u32 {
    tokens.clamp(MAX_BLOCK_ROWS, PROMPT_ROWS)
}

/// Emits up to `most` tokens after `prompt`, until one of `stops`. `feed`
/// appends tokens to a sequence and returns the next ones, as
/// [`Sequence::feed_unless`]: none if it was cancelled. `emit` may end it too.
pub fn generate<E>(
    prompt: &[u32],
    most: usize,
    stops: &[u32],
    mut feed: impl FnMut(&[u32]) -> std::result::Result<Vec<u32>, E>,
    mut emit: impl FnMut(u32) -> ControlFlow<()>,
) -> std::result::Result<Finish, E> {
    if most == 0 {
        return Ok(Finish::Length);
    }
    let mut emitted = 0;
    let mut chosen = feed(prompt)?;
    loop {
        for &token in &chosen {
            if stops.contains(&token) {
                return Ok(Finish::Stop);
            }
            if emit(token).is_break() {
                return Ok(Finish::Cancelled);
            }
            emitted += 1;
            if emitted == most {
                return Ok(Finish::Length);
            }
        }
        let Some(&last) = chosen.last() else {
            return Ok(Finish::Cancelled);
        };
        chosen = feed(&[last])?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Generates after a prompt of 7 and 8 with a model that counts on,
    /// `ahead` tokens a time: what it emitted, what it was fed, and why it
    /// ended.
    fn count_on(ahead: u32, most: usize, stops: &[u32]) -> (Vec<u32>, Vec<Vec<u32>>, Finish) {
        let (mut emitted, mut fed) = (Vec::new(), Vec::new());
        let feed = |tokens: &[u32]| {
            fed.push(tokens.to_vec());
            let last = tokens[tokens.len() - 1];
            Ok::<_, ()>((1..=ahead).map(|n| last + n).collect())
        };
        let emit = |token| {
            emitted.push(token);
            ControlFlow::Continue(())
        };
        let finish = generate(&[7, 8], most, stops, feed, emit).unwrap();
        (emitted, fed, finish)
    }

    #[test]
    fn feeds_the_prompt_then_each_token_but_the_last() {
        let (emitted, fed, finish) = count_on(1, 3, &[]);
        assert_eq!(emitted, [9, 10, 11]);
        assert_eq!(fed, [vec![7, 8], vec![9], vec![10]]);
        assert_eq!(finish, Finish::Length);
    }

    #[test]
    fn of_several_tokens_the_last_is_fed() {
        let (emitted, fed, finish) = count_on(3, 5, &[]);
        assert_eq!(emitted, [9, 10, 11, 12, 13]);
        assert_eq!(fed, [vec![7, 8], vec![11]]);
        assert_eq!(finish, Finish::Length);
        assert_eq!(count_on(3, 9, &[13]).0, [9, 10, 11, 12]);
    }

    #[test]
    fn a_stop_token_ends_it_unseen() {
        assert_eq!(count_on(1, 9, &[3, 11]).0, [9, 10]);
        assert_eq!(count_on(1, 9, &[3, 11]).2, Finish::Stop);
        assert!(count_on(1, 9, &[9]).0.is_empty());
    }

    #[test]
    fn no_tokens_need_no_model() {
        assert_eq!(count_on(1, 0, &[]), (vec![], vec![], Finish::Length));
    }

    #[test]
    fn it_ends_where_the_caller_breaks() {
        let (mut emitted, mut steps) = (Vec::new(), 0);
        let feed = |tokens: &[u32]| {
            steps += 1;
            Ok::<_, ()>(vec![tokens[0] + 1, tokens[0] + 2])
        };
        let finish = generate(&[7], 9, &[], feed, |token| {
            emitted.push(token);
            match token {
                10 => ControlFlow::Break(()),
                _ => ControlFlow::Continue(()),
            }
        });
        assert_eq!(finish, Ok(Finish::Cancelled));
        assert_eq!((emitted, steps), (vec![8, 9, 10], 2));
    }

    #[test]
    fn a_step_that_chooses_nothing_was_cancelled() {
        let emit = |_| ControlFlow::Continue(());
        let finish = generate(&[7, 8], 9, &[], |_| Ok::<_, ()>(vec![]), emit);
        assert_eq!(finish, Ok(Finish::Cancelled));
    }

    #[test]
    fn a_failed_step_is_returned() {
        let emit = |_| ControlFlow::Continue(());
        let failed = generate(&[1], 2, &[], |_| Err("step"), emit);
        assert_eq!(failed, Err("step"));
    }
}
