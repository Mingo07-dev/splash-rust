//! Decoding of one sequence: its prompt, then a step for each token, or for a
//! few with a draft that guesses them.

use std::ops::ControlFlow;

use splash_metal::{CommandGraph, Device, Running, SubmitOptions};
use splash_model::draft::{Draft, DraftCheckpoint};
use splash_model::ops::{
    Guesses, LaneRows, MAX_BLOCK_ROWS, MAX_LANES, MAX_PROMPT_ROWS, Tree, path_rows,
};
use splash_model::sampling::Sampling;
use splash_model::selection::RowMode;
use splash_model::target::{PictureRows, TargetModel, TargetScratch, TargetStates};
use splash_model::{ModelError, Result};

use crate::picture::{Encoder, Picture, Pictures};
use crate::prefix::Prefix;
use crate::sampler::Sampler;
use crate::speculation::{Speculation, Trial};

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
pub struct Sequence<'a, M: TargetModel> {
    device: &'a Device,
    model: &'a M,
    scratch: M::Scratch,
    states: M::States,
    sampler: Sampler,
    /// Tokens it has room for.
    room: u32,
    /// The last decode step: the next graph puts what counts in the states.
    stepped: Option<Stepped<M::Step>>,
    /// The draft of every prompt's speculation.
    draft: Option<&'a Draft>,
    speculation: Option<Speculation<'a>>,
    /// The prompt, for the next one to go on from.
    prefix: Prefix<Copy<M::States>>,
    /// Those of the prompt.
    pictures: Pictures<'a>,
}

/// A decode step that ran.
struct Stepped<S> {
    step: S,
    /// One a row.
    tokens: Vec<u32>,
    /// The rows that count, each after the one before it, as a mask.
    path: u32,
}

/// The states after some of a prompt.
struct Copy<S: TargetStates> {
    states: S::Checkpoint,
    /// What the draft had read, if there is one.
    draft: Option<DraftCheckpoint>,
}

impl<'a, M: TargetModel> Sequence<'a, M> {
    /// An empty greedy sequence with room for `tokens` tokens.
    pub fn new(device: &'a Device, model: &'a M, tokens: u32) -> Result<Self> {
        Ok(Self {
            device,
            model,
            scratch: model.scratch(device, 1, step_rows(tokens), tokens)?,
            states: model.states(device, 1, tokens)?,
            sampler: Sampler::new(device, model.sizes().vocabulary, Sampling::GREEDY, 0)?,
            room: tokens,
            stepped: None,
            draft: None,
            speculation: None,
            prefix: Prefix::new(M::COPIES),
            pictures: Pictures::default(),
        })
    }

    /// The sequence, still empty, choosing its tokens as `sampling` asks; the
    /// same `seed` draws the same ones.
    pub fn with_sampling(mut self, sampling: Sampling, seed: u64) -> Result<Self> {
        self.sampler = Sampler::new(self.device, self.model.sizes().vocabulary, sampling, seed)?;
        Ok(self)
    }

    /// The sequence, still empty, trying the tokens `draft` proposes several a
    /// step. If the model's rows are [`RowMode::Independent`], they are those it
    /// would choose without, or drawn ones as likely as without.
    pub fn with_draft(mut self, draft: &'a Draft) -> Result<Self> {
        let rows = step_rows(self.room);
        let layers = &draft.dims.captured_layers;
        self.scratch = self
            .model
            .capturing(self.device, self.scratch, layers, rows)?;
        self.draft = Some(draft);
        self.speculation = Some(Speculation::new(self.device, draft, rows)?);
        Ok(self)
    }

    /// The sequence, still empty, taking prompts with pictures, whose rows
    /// `encoder` makes.
    pub fn with_encoder(mut self, encoder: &'a dyn Encoder) -> Self {
        self.pictures.encoder = Some(encoder);
        self
    }

    /// Has the next [`Self::resume`] begin with nothing, and encode a picture
    /// that a prompt before it had.
    pub fn forget_prompt(&mut self) {
        self.prefix.forget();
        self.pictures.forget();
    }

    /// Makes the sequence ready for another `prompt`, whatever became of the
    /// one before: it goes back to the last copy of its states that the new one
    /// begins with, or to nothing. Returns how many tokens it holds; the rest
    /// of `prompt`, one at least, is what to feed next. It then chooses as a
    /// new one with this `sampling` and `seed` would, but for the rounding of a
    /// prompt read in other steps.
    pub fn resume(&mut self, prompt: &[u32], sampling: Sampling, seed: u64) -> Result<usize> {
        self.resume_with_pictures(prompt, Vec::new(), sampling, seed)
    }

    /// As [`Self::resume`], for a `prompt` some of whose tokens the `pictures`
    /// stand in for, given in their order: the rest of it is fed in the same
    /// way. A picture is encoded when a step first reaches it, and not if it
    /// lies in what the sequence holds or was seen lately. Pictures that the
    /// prompt cannot have are refused before anything changes.
    pub fn resume_with_pictures(
        &mut self,
        prompt: &[u32],
        pictures: Vec<Picture>,
        sampling: Sampling,
        seed: u64,
    ) -> Result<usize> {
        self.pictures.check(&pictures, prompt.len())?;
        let places: Vec<_> = pictures.iter().map(Picture::place).collect();
        let (device, model) = (self.device, self.model);
        self.stepped = None;
        self.sampler = Sampler::new(device, model.sizes().vocabulary, sampling, seed)?;
        let resumed = self.prefix.resume(prompt, &places);
        let held = resumed.as_ref().map_or(0, |(tokens, _)| *tokens);
        self.pictures.begin(pictures, held);
        let Some((tokens, copy)) = resumed else {
            self.states.reset()?;
            let rows = step_rows(self.room);
            let speculation = |draft| Speculation::new(device, draft, rows);
            self.speculation = self.draft.map(speculation).transpose()?;
            return Ok(0);
        };
        self.states.restore(0, &copy.states)?;
        if let (Some(speculation), Some(draft)) = (&mut self.speculation, &copy.draft) {
            speculation.restore(draft)?;
        }
        self.sampler.recall(&prompt[..tokens])?;
        Ok(tokens)
    }

    /// Appends `tokens`, the first time the prompt and then output, and returns
    /// the tokens chosen after them, one or with a draft a few: all but the
    /// last are appended already, and that one goes in the next call. Many take
    /// a prompt's steps, but only before the first decode step. After an error
    /// the sequence is of no use until a [`Self::resume`].
    ///
    /// # Panics
    ///
    /// If `tokens` is empty.
    pub fn feed(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        self.feed_unless(tokens, &|| false)
    }

    /// As [`Self::feed`], but a prompt, whose steps may take minutes, is given
    /// up when it is `cancelled`, also within a step or a picture's encoding, a
    /// few of whose command buffers still run. It then returns no tokens, and
    /// the sequence is of no use until a [`Self::resume`].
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
        // Only a prompt's step takes a picture's rows, also a single one.
        let is_prompt = tokens.len() > 1 || !self.pictures.are_read();
        if is_prompt && self.states.takes_prompt(0) {
            let chosen = self.prompt(tokens, cancelled);
            if chosen.is_err() {
                self.prefix.forget();
            }
            if chosen.as_ref().map_or(true, Vec::is_empty) {
                // Nothing reads the pictures that were still to come.
                self.pictures.begin(Vec::new(), 0);
            }
            return chosen;
        }
        if let ([anchor], Some(_)) = (tokens, &self.speculation) {
            return self.speculate(*anchor);
        }
        let most = match self.model.mode() {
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
            let choice = steps.peek().is_none().then_some(choice);
            let chain = Tree::chain(tokens.len() as u32)?;
            self.step(tokens, &chain, choice, None)?;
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
        let (asked, opening) = tokens.split_at(left.saturating_sub(M::OPENING));
        let steps = asked.chunks(PROMPT_ROWS as usize);
        for tokens in steps.chain((!opening.is_empty()).then_some(opening)) {
            if cancelled() {
                // The step still running is waited for as it is dropped.
                return Ok(Vec::new());
            }
            // A prompt that is all opening goes on from a copy as good.
            let opens = left == opening.len() && !asked.is_empty();
            if opens || self.prefix.is_copy_due() {
                if let Some(before) = running.take() {
                    before.wait()?;
                }
                self.keep_copy()?;
            }
            let start = self.states.committed(0) as usize;
            let step = start..start + tokens.len();
            let Some(pictures) = self.pictures.rows(self.device, step, cancelled)? else {
                return Ok(Vec::new());
            };
            left -= tokens.len();
            let Some(next) = self.start_prompt(tokens, &pictures, left, cancelled)? else {
                return Ok(Vec::new());
            };
            if let Some(before) = running.replace(next) {
                before.wait()?;
            }
        }
        if let Some(step) = running {
            step.wait()?;
        }
        if opening.is_empty() {
            self.keep_copy()?;
        }
        // A prompt's step leaves the logits of its last row alone.
        Ok(vec![self.sampler.token(0)?])
    }

    /// Keeps the states for a prompt that begins as this one so far. No step
    /// may be running.
    fn keep_copy(&mut self) -> Result<()> {
        let speculation = self.speculation.as_ref();
        self.prefix.make_room();
        self.prefix.keep(Copy {
            states: self.states.checkpoint(0)?,
            draft: speculation.map(Speculation::checkpoint).transpose()?,
        });
        Ok(())
    }

    /// Starts a step of a prompt with `left` tokens after its own; the last one
    /// chooses the next token. `None` if it is `cancelled` before all of it is
    /// with the GPU.
    fn start_prompt(
        &mut self,
        tokens: &[u32],
        pictures: &[PictureRows],
        left: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<Running>> {
        let (device, states) = (self.device, &mut self.states);
        let start = states.committed(0);
        let step = self.model.prompt(device, states, 0, tokens, pictures)?;
        let mut graph = CommandGraph::new();
        self.model.decode(&mut graph, &step, &self.scratch)?;
        // The draft reads every row: any of them may be in a copy's window.
        if let Some(speculation) = &mut self.speculation {
            speculation.follow(&mut graph, device, &self.scratch, start, tokens)?;
        }
        if left == 0 {
            let row = LaneRows { first: 0, rows: 1 };
            self.sampler
                .select(&mut graph, device, self.scratch.logits(), row, None)?;
        }
        let running = device.start_unless(graph, SubmitOptions::default(), cancelled)?;
        // Also of a step given up, which may have written over what a copy lacks.
        states.keep_prompt(&step);
        self.prefix.read(tokens);
        Ok(running)
    }

    /// Runs a decode step of `tokens` that follow one another as `tree` has
    /// them, and chooses those after the rows `choice`, which follow `guesses`
    /// if any. The path of its last row counts unless [`Self::stepped`] is
    /// told otherwise.
    fn step(
        &mut self,
        tokens: &[u32],
        tree: &Tree,
        choice: Option<LaneRows>,
        guesses: Option<Guesses>,
    ) -> Result<()> {
        let mut graph = CommandGraph::new();
        self.commit(&mut graph)?;
        let (device, states) = (self.device, &mut self.states);
        let trees = std::slice::from_ref(tree);
        let step = self
            .model
            .step_trees(device, states, &[0], &[tokens], trees)?;
        self.model.decode_first(&mut graph, &step, &self.scratch)?;
        let first = device.start(graph, SubmitOptions::default())?;
        let mut graph = CommandGraph::new();
        self.model.decode_rest(&mut graph, &step, &self.scratch)?;
        if let Some(rows) = choice {
            self.sampler
                .select(&mut graph, device, self.scratch.logits(), rows, guesses)?;
        }
        device.run(&graph)?;
        first.wait()?;
        self.stepped = Some(Stepped {
            step,
            tokens: tokens.to_vec(),
            path: tree.path(tree.rows() - 1),
        });
        Ok(())
    }

    /// Puts what counts of the last decode step in the states, and in what the
    /// draft reads.
    fn commit(&mut self, graph: &mut CommandGraph) -> Result<()> {
        let Some(Stepped { step, tokens, path }) = self.stepped.take() else {
            return Ok(());
        };
        let start = self.states.committed(0);
        self.states.accept(self.device, graph, &step, &[path])?;
        let Some(speculation) = &mut self.speculation else {
            return Ok(());
        };
        let tokens: Vec<u32> = path_rows(path).map(|row| tokens[row as usize]).collect();
        speculation.gather(graph, &self.scratch, path)?;
        speculation.follow(graph, self.device, &self.scratch, start, &tokens)
    }

    /// Appends `anchor` and what the draft guesses right of the tokens after
    /// it; returns these and the one the model chooses next.
    fn speculate(&mut self, anchor: u32) -> Result<Vec<u32>> {
        let mut graph = CommandGraph::new();
        self.commit(&mut graph)?;
        let room = self.room.saturating_sub(self.states.committed(0) + 1) as usize;
        let Some(speculation) = &self.speculation else {
            return Err(ModelError::Unsupported("a guess without a draft".into()));
        };
        let lattice = speculation.lattice(graph, self.device, self.model, anchor)?;
        let Trial {
            tokens,
            tree,
            drawn,
        } = match self.sampler.draws() {
            Some(draws) => Trial::drawn::<M>(anchor, &lattice, room, draws)?,
            None => Trial::greedy::<M>(anchor, &lattice, room, self.model.takes_trees())?,
        };
        let guesses = Guesses {
            tokens: &tokens,
            tree: &tree,
            drawn: &drawn,
        };
        let rows = LaneRows {
            first: 0,
            rows: tree.rows(),
        };
        self.step(&tokens, &tree, Some(rows), Some(guesses))?;
        let (chosen, path) = self.sampler.accept(&tokens, &tree)?;
        if let Some(stepped) = &mut self.stepped {
            stepped.path = path;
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
