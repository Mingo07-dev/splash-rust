//! What the engine and a draft use of a model, whatever its family: each one
//! implements it for its own.

use splash_gguf::GgufFile;
use splash_metal::{Buffer, CommandGraph, Device};

use crate::draft::DraftHead;
use crate::ops::{Block, Tree};
use crate::planes::Planes;
use crate::sampling::Sampling;
use crate::selection::RowMode;
use crate::vision::PatchGrid;
use crate::{ModelError, Result};

/// What a draft shares with the model it was made for.
pub trait DraftTarget {
    fn sizes(&self) -> TargetSizes;

    /// The embedded `tokens`, bf16.
    fn embed_tokens(
        &self,
        graph: &mut CommandGraph,
        device: &Device,
        tokens: &[u32],
        output: &Buffer,
    ) -> Result<()>;

    /// The inverse frequency of each of `pairs` rotated pairs of base `theta`,
    /// by the roundings of the family's upstream.
    fn inverse_frequencies(&self, theta: f32, pairs: u32) -> Vec<f32>;

    /// The head over the whole vocabulary, without its norm.
    fn vocabulary_head(&self) -> &Planes;

    /// Heads over the parts of the vocabulary that most texts keep to, the
    /// smallest first, which a draft proposes with sooner. The model is that in
    /// `file`.
    fn narrower_heads(&self, _device: &Device, _file: &GgufFile) -> Result<Vec<DraftHead>> {
        Ok(Vec::new())
    }
}

/// A model that takes tokens in and leaves logits, whose tokens a draft may
/// guess.
pub trait TargetModel: DraftTarget {
    /// What its lanes carry from step to step.
    type States: TargetStates<Step = Self::Step>;
    /// A decode step of some lanes, or a part of one's prompt.
    type Step;
    /// What the layers of a command graph share, and what they leave.
    type Scratch: TargetScratch;

    /// The tokens that end a text.
    const STOP_TOKENS: &'static [u32];
    /// How tokens are chosen when a request does not say.
    const DEFAULT_SAMPLING: Sampling;
    /// The most tokens a lane may hold.
    const MOST_TOKENS: u32;
    /// Copies of a lane's states kept at most on the way through a prompt, for
    /// others that begin as it does.
    const COPIES: usize;
    /// Tokens at the end of a chat's prompt that only open the answer, and that
    /// the next turn may lack: the prompt's own copy is kept before them.
    const OPENING: usize = 0;
    /// Milliseconds of a cycle that tries 0, 1, ... guesses, as measured.
    const CYCLE_COSTS: &'static [f32];

    /// How the rows of its steps are computed.
    fn mode(&self) -> RowMode;

    /// Whether a step's tokens may follow one another otherwise than in a chain.
    fn takes_trees(&self) -> bool;

    /// Empty states of `lanes` lanes, each for up to `tokens` tokens.
    fn states(&self, device: &Device, lanes: usize, tokens: u32) -> Result<Self::States>;

    /// Scratch for steps of up to `lanes` lanes of up to `tokens` tokens, and
    /// `rows` rows in all, or prompts of as many.
    fn scratch(
        &self,
        device: &Device,
        lanes: usize,
        rows: u32,
        tokens: u32,
    ) -> Result<Self::Scratch>;

    /// Has the steps leave the outputs of `layers` in `scratch`, one of
    /// [`Self::scratch`] for as many `rows`.
    fn capturing(
        &self,
        device: &Device,
        scratch: Self::Scratch,
        layers: &[u32],
        rows: u32,
    ) -> Result<Self::Scratch>;

    /// The next step of `lanes`, each of which takes its `tokens`, which follow
    /// one another as its tree has them: only as a chain unless it
    /// [`Self::takes_trees`]. Until [`TargetStates::accept`], another
    /// step of a lane replaces this one.
    fn step_trees(
        &self,
        device: &Device,
        states: &mut Self::States,
        lanes: &[usize],
        tokens: &[&[u32]],
        trees: &[Tree],
    ) -> Result<Self::Step>;

    /// The next `tokens` of a lane's prompt, as many as the scratch has rows,
    /// some of which `pictures` may stand in for. The lane must take one
    /// ([`TargetStates::takes_prompt`]). Until [`TargetStates::keep_prompt`],
    /// another step of the lane replaces this one.
    fn prompt(
        &self,
        device: &Device,
        states: &mut Self::States,
        lane: usize,
        tokens: &[u32],
        pictures: &[PictureRows],
    ) -> Result<Self::Step>;

    /// The logits of every row of a decode step, or of a prompt's last.
    fn decode(
        &self,
        graph: &mut CommandGraph,
        step: &Self::Step,
        scratch: &Self::Scratch,
    ) -> Result<()> {
        self.decode_first(graph, step, scratch)?;
        self.decode_rest(graph, step, scratch)
    }

    /// What of [`Self::decode`] the GPU can run while [`Self::decode_rest`] is
    /// put together.
    fn decode_first(
        &self,
        graph: &mut CommandGraph,
        step: &Self::Step,
        scratch: &Self::Scratch,
    ) -> Result<()>;

    /// What comes after [`Self::decode_first`], to the logits.
    fn decode_rest(
        &self,
        graph: &mut CommandGraph,
        step: &Self::Step,
        scratch: &Self::Scratch,
    ) -> Result<()>;
}

/// Rows of a picture that a step takes in the place of its tokens' embedded
/// ones: all of the picture's or a part.
#[derive(Clone, Debug)]
pub struct PictureRows {
    /// The first of the step's rows that they take the place of.
    pub first: u32,
    pub count: u32,
    /// The whole picture's.
    pub grid: PatchGrid,
    /// Rows of the picture before these, which earlier steps took.
    pub skipped: u32,
    /// bf16, as wide as the model, one after another.
    pub rows: Buffer,
}

/// The rows of a target's layer that a draft reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Taps {
    /// Those the layer leaves.
    Outputs,
    /// The normalized ones it takes, or, by the number of layers, the head.
    Inputs,
}

/// The sizes of a model that a draft must have been made for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetSizes {
    pub layers: u32,
    /// What a draft reads of a layer.
    pub taps: Taps,
    pub hidden: u32,
    pub vocabulary: u32,
}

/// What the lanes of a [`TargetModel`] carry from step to step.
pub trait TargetStates {
    type Step;
    /// What a lane carries on after some tokens.
    type Checkpoint;

    /// Tokens the lane has accepted: the position of its next step's first row.
    fn committed(&self, lane: usize) -> u32;

    /// Empties the lanes, which keep their room. No step may be running.
    fn reset(&mut self) -> Result<()>;

    /// What brings a lane back to the tokens it holds with [`Self::restore`]:
    /// not after a decode step, nor while a step is running.
    fn checkpoint(&self, lane: usize) -> Result<Self::Checkpoint>;

    /// Goes back to a [`Self::checkpoint`] of the lane, which since then has
    /// taken only tokens after it: going back to one ends those after it. No
    /// step may be running.
    fn restore(&mut self, lane: usize, checkpoint: &Self::Checkpoint) -> Result<()>;

    /// Whether the lane takes a [`TargetModel::prompt`]: not after a decode
    /// step.
    fn takes_prompt(&self, lane: usize) -> bool;

    /// Goes on from the rows of the last [`TargetModel::prompt`], whose graph
    /// writes all they leave: it must have been started, and may still run.
    fn keep_prompt(&mut self, step: &Self::Step);

    /// Keeps rows of each lane of the last step, a bit each: the path to one of
    /// them. `graph` must run after the step's own and before the next step's.
    fn accept(
        &mut self,
        device: &Device,
        graph: &mut CommandGraph,
        step: &Self::Step,
        paths: &[u32],
    ) -> Result<()>;
}

/// What the steps of a [`TargetModel`] leave.
pub trait TargetScratch {
    /// f32, a row of the vocabulary for each row of a decode step, or one for
    /// a prompt's last row.
    fn logits(&self) -> &Buffer;

    /// bf16, for each row of a step the outputs of the layers it captures one
    /// after the other: only after [`TargetModel::capturing`].
    fn captured(&self) -> Option<&Buffer>;
}

/// The rows of a [`TargetModel::step_trees`] of `model`.
pub(crate) fn step_block(
    device: &Device,
    model: &impl TargetModel,
    tokens: &[&[u32]],
    trees: &[Tree],
) -> Result<Block> {
    let rows: Vec<u32> = trees.iter().map(Tree::rows).collect();
    let given = tokens.iter().map(|t| t.len() as u32);
    let taken = model.takes_trees() || trees.iter().all(Tree::is_chain);
    if !given.eq(rows.iter().copied()) || !taken {
        return Err(ModelError::Unsupported(format!("trees of {rows:?} rows")));
    }
    match model.mode() {
        RowMode::Shared => Block::chains(device, &rows),
        RowMode::Independent => Block::rows_apart(device, trees),
    }
}

/// Refuses pictures' rows of another width than `hidden`, past the `step_rows`,
/// in another order than the step's or past their picture's end.
pub(crate) fn check_pictures(pictures: &[PictureRows], hidden: u32, step_rows: u32) -> Result<()> {
    let mut free = 0;
    for picture in pictures {
        let PictureRows {
            first, count, rows, ..
        } = picture;
        let bytes = *count as usize * hidden as usize * size_of::<u16>();
        let end = u64::from(*first) + u64::from(*count);
        let of_picture = u64::from(picture.skipped) + u64::from(*count);
        if rows.len() != bytes
            || u64::from(*first) < free
            || end > u64::from(step_rows)
            || of_picture > u64::from(picture.grid.tokens())
        {
            return Err(ModelError::Unsupported(format!(
                "{count} picture rows in {} bytes from row {first} of a step of {step_rows}",
                rows.len()
            )));
        }
        free = end;
    }
    Ok(())
}

/// Refuses tokens that no row of a `vocabulary` is for.
pub(crate) fn check_tokens(tokens: &[u32], vocabulary: u32) -> Result<()> {
    match tokens.iter().find(|&&t| t >= vocabulary) {
        Some(token) => Err(ModelError::Unsupported(format!("token {token}"))),
        None => Ok(()),
    }
}
