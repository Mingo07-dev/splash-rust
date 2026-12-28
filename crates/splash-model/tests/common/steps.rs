//! Decode steps of several rows, and whether a row's logits are the bits it
//! has alone.

use std::time::Duration;

use splash_metal::{CommandGraph, Device};
use splash_model::ops::{MAX_PROMPT_ROWS, Tree, path_rows};
use splash_model::target::{TargetModel, TargetScratch, TargetStates};

use super::rows::run;

/// Rows of a draft's step, and how many of them are kept in turn.
pub const DRAFT_ROWS: usize = 8;
const KEPT: [usize; 4] = [1, 3, 8, 5];

/// A step's rows.
pub struct Rows {
    pub tokens: Vec<u32>,
    pub tree: Tree,
    /// Those kept, a bit each.
    pub path: u32,
}

impl Rows {
    /// Rows one after another, of which the first `kept` are.
    fn chain(tokens: Vec<u32>, kept: usize) -> Self {
        let tree = Tree::chain(tokens.len() as u32).unwrap();
        let path = tree.path(kept as u32 - 1);
        Self { tokens, tree, path }
    }
}

/// `forced` in steps of `rows` tokens, all kept.
pub fn chunks(forced: &[u32], rows: usize) -> Vec<Rows> {
    let step = |tokens: &[u32]| Rows::chain(tokens.to_vec(), tokens.len());
    forced.chunks(rows).map(step).collect()
}

/// A wrong token for a row.
pub fn wrong(row: usize) -> u32 {
    1000 + 7 * row as u32
}

/// `forced` in steps of [`DRAFT_ROWS`] tokens of which some are right.
pub fn drafts(forced: &[u32]) -> Vec<Rows> {
    let mut steps = Vec::new();
    let mut left = forced;
    for kept in KEPT.into_iter().cycle() {
        if left.is_empty() {
            break;
        }
        let (right, rest) = left.split_at(kept.min(left.len()));
        let wrong = (right.len()..DRAFT_ROWS).map(wrong);
        let tokens = right.iter().copied().chain(wrong).collect();
        steps.push(Rows::chain(tokens, right.len()));
        left = rest;
    }
    steps
}

/// The logits of the kept rows of `steps` after `prompt`, and the GPU's mean
/// time a step.
pub fn logits_of<M: TargetModel>(
    device: &Device,
    model: &M,
    prompt: &[u32],
    steps: &[Rows],
) -> (Vec<Vec<f32>>, Duration) {
    let kept: u32 = steps.iter().map(|step| step.path.count_ones()).sum();
    let tokens = (prompt.len() + DRAFT_ROWS) as u32 + kept;
    let scratch = model.scratch(device, 1, MAX_PROMPT_ROWS, tokens).unwrap();
    let mut states = model.states(device, 1, tokens).unwrap();
    for chunk in prompt.chunks(MAX_PROMPT_ROWS as usize) {
        let step = model.prompt(device, &mut states, 0, chunk, &[]).unwrap();
        run(device, |g| model.decode(g, &step, &scratch).unwrap());
        states.keep_prompt(&step);
    }
    logits_after(device, model, &mut states, &scratch, steps)
}

/// The logits of the kept rows of `steps` after what the `states` hold, and the
/// GPU's mean time a step.
pub fn logits_after<M: TargetModel>(
    device: &Device,
    model: &M,
    states: &mut M::States,
    scratch: &M::Scratch,
    steps: &[Rows],
) -> (Vec<Vec<f32>>, Duration) {
    let (mut logits, mut time) = (Vec::new(), Duration::ZERO);
    for Rows { tokens, tree, path } in steps {
        let trees = std::slice::from_ref(tree);
        let step = model.step_trees(device, states, &[0], &[tokens], trees);
        let step = step.unwrap();
        let mut graph = CommandGraph::new();
        model.decode(&mut graph, &step, scratch).unwrap();
        states.accept(device, &mut graph, &step, &[*path]).unwrap();
        time += device.run(&graph).unwrap().gpu_time;
        logits.extend(path_rows(*path).map(|row| logits_row(model, scratch, row as usize)));
    }
    (logits, time / steps.len() as u32)
}

/// A row of the last step's logits.
pub fn logits_row<M: TargetModel>(model: &M, scratch: &M::Scratch, row: usize) -> Vec<f32> {
    let bytes = model.sizes().vocabulary as usize * size_of::<f32>();
    let row = scratch.logits().view(row * bytes, bytes).unwrap();
    row.read().unwrap()
}

/// The rows of which a logit's bits differ, and how many do.
pub fn differing(want: &[Vec<f32>], got: &[Vec<f32>]) -> Vec<(usize, usize)> {
    assert_eq!(want.len(), got.len());
    let rows = want.iter().zip(got).enumerate();
    rows.filter_map(|(row, (want, got))| {
        let bits = want.iter().zip(got);
        let count = bits.filter(|(w, g)| w.to_bits() != g.to_bits()).count();
        (count > 0).then_some((row, count))
    })
    .collect()
}
