//! The whole model on M6's weights in decode steps of independent rows: a
//! row's logits are the same bits whatever rows share its step, so that a
//! draft's rows, a chain or a tree, leave what they would have left one by one.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-model --release
//! --test m6_rows -- --ignored --nocapture`, with the ids of
//! `scripts/oracle/dump_long.py` in `testdata/oracle/long`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::time::Duration;

use common::*;
use splash_metal::CommandGraph;
use splash_model::ops::{MAX_PROMPT_ROWS, Tree, path_rows};
use splash_model::qwen4::graph::{Model, States};
use splash_model::selection::RowMode;
use splash_model::target::TargetModel;

/// Tokens before the decode steps: few, just under what the dense attention
/// reads (its 2051st is in the second step of eight), and past it.
const STARTS: [usize; 3] = [100, 2040, 6000];
/// Tokens the steps take in all.
const FORCED: usize = 32;
/// Rows of a draft's step, and how many of them are kept in turn.
const DRAFT_ROWS: usize = 8;
const KEPT: [usize; 4] = [1, 3, 8, 5];

/// Trees of [`DRAFT_ROWS`] rows by the parents of those after the first, and the
/// row whose path is kept in turn: on the path that goes on, or a leaf of it.
const TREES: [([u32; DRAFT_ROWS - 1], u32); 6] = [
    ([0, 0, 2, 2, 4, 4, 6], 7),
    ([0, 0, 2, 2, 4, 4, 6], 3),
    ([0, 0, 0, 3, 3, 5, 6], 2),
    ([0, 1, 1, 3, 4, 4, 4], 6),
    ([0, 0, 0, 3, 3, 5, 6], 5),
    ([0, 0, 0, 0, 0, 0, 0], 0),
];

/// A step's rows.
struct Rows {
    tokens: Vec<u32>,
    tree: Tree,
    /// Those kept, a bit each.
    path: u32,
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
fn chunks(forced: &[u32], rows: usize) -> Vec<Rows> {
    let step = |tokens: &[u32]| Rows::chain(tokens.to_vec(), tokens.len());
    forced.chunks(rows).map(step).collect()
}

/// A wrong token for a row.
fn wrong(row: usize) -> u32 {
    1000 + 7 * row as u32
}

/// `forced` in steps of [`DRAFT_ROWS`] tokens of which some are right.
fn drafts(forced: &[u32]) -> Vec<Rows> {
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

/// `forced` in steps of [`TREES`], whose other rows are wrong.
fn trees(forced: &[u32]) -> Vec<Rows> {
    let mut steps = Vec::new();
    let mut left = forced;
    for (parents, last) in TREES.into_iter().cycle() {
        let tree = Tree::after(&parents).unwrap();
        let path = tree.path(last);
        let Some((right, rest)) = left.split_at_checked(path.count_ones() as usize) else {
            break;
        };
        let mut tokens: Vec<_> = (0..DRAFT_ROWS).map(wrong).collect();
        for (row, &token) in path_rows(path).zip(right) {
            tokens[row as usize] = token;
        }
        steps.push(Rows { tokens, tree, path });
        left = rest;
    }
    steps.extend(chunks(left, 1));
    steps
}

/// The logits of the kept rows of `steps` after `prompt`, and the GPU's mean
/// time a step.
fn logits_of(m6: &M6, model: &Model, prompt: &[u32], steps: &[Rows]) -> (Vec<Vec<f32>>, Duration) {
    let device = &m6.device;
    let tokens = (prompt.len() + FORCED + DRAFT_ROWS) as u32;
    let scratch = model.scratch(device, 1, MAX_PROMPT_ROWS, tokens).unwrap();
    let mut states = States::new(device, &model.dims, 1, tokens).unwrap();
    for chunk in prompt.chunks(MAX_PROMPT_ROWS as usize) {
        let step = model.prompt(device, &mut states, 0, chunk).unwrap();
        m6.run(|g| model.decode(g, &step, &scratch).unwrap());
        states.keep_prompt(&step);
    }
    let vocabulary = model.dims.vocabulary as usize;
    let (mut logits, mut time) = (Vec::new(), Duration::ZERO);
    for Rows { tokens, tree, path } in steps {
        let trees = std::slice::from_ref(tree);
        let step = model.step_trees(device, &mut states, &[0], &[tokens], trees);
        let step = step.unwrap();
        let mut graph = CommandGraph::new();
        model.decode(&mut graph, &step, &scratch).unwrap();
        states.accept(device, &mut graph, &step, &[*path]).unwrap();
        time += device.run(&graph).unwrap().gpu_time;
        let row = vocabulary * size_of::<f32>();
        let kept = path_rows(*path).map(|r| scratch.logits.view(r as usize * row, row).unwrap());
        logits.extend(kept.map(|row| row.read::<f32>().unwrap()));
    }
    (logits, time / steps.len() as u32)
}

/// The rows of which a logit's bits differ, and how many do.
fn differing(want: &[Vec<f32>], got: &[Vec<f32>]) -> Vec<(usize, usize)> {
    assert_eq!(want.len(), got.len());
    let rows = want.iter().zip(got).enumerate();
    rows.filter_map(|(row, (want, got))| {
        let bits = want.iter().zip(got);
        let count = bits.filter(|(w, g)| w.to_bits() != g.to_bits()).count();
        (count > 0).then_some((row, count))
    })
    .collect()
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn a_rows_logits_do_not_depend_on_its_steps_other_rows() {
    let m6 = M6::open();
    let mut model = Model::load(&m6.device, &m6.file).unwrap();
    let ids = oracle_ids(STARTS[2] + FORCED);
    let mut failed = Vec::new();
    for start in STARTS {
        let (prompt, forced) = (&ids[..start], &ids[start..][..FORCED]);
        model.mode = RowMode::Shared;
        let (_, plain) = logits_of(&m6, &model, prompt, &chunks(forced, 1));
        let (_, shared) = logits_of(&m6, &model, prompt, &chunks(forced, 8));
        model.mode = RowMode::Independent;
        let (alone, one) = logits_of(&m6, &model, prompt, &chunks(forced, 1));
        println!("after {start}: {plain:.1?} a row and {shared:.1?} eight shared, {one:.1?} a row");
        for (name, steps) in [
            ("steps of 8", chunks(forced, 8)),
            ("steps of 3", chunks(forced, 3)),
            ("drafts", drafts(forced)),
            ("trees", trees(forced)),
        ] {
            let (got, time) = logits_of(&m6, &model, prompt, &steps);
            let differing = differing(&alone, &got);
            println!("  {name}: {time:.1?} a step, rows that differ: {differing:?}");
            if !differing.is_empty() {
                failed.push((start, name));
            }
        }
    }
    assert!(failed.is_empty(), "other bits: {failed:?}");
}
