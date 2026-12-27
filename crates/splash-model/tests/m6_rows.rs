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

use common::steps::{DRAFT_ROWS, Rows, chunks, differing, drafts, logits_of, wrong};
use common::{M6, oracle_ids};
use splash_model::ops::{Tree, path_rows};
use splash_model::qwen4::graph::Model;
use splash_model::selection::RowMode;

/// Tokens before the decode steps: few, just under what the dense attention
/// reads (its 2051st is in the second step of eight), and past it.
const STARTS: [usize; 3] = [100, 2040, 6000];
/// Tokens the steps take in all.
const FORCED: usize = 32;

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
        let (_, plain) = logits_of(&m6.device, &model, prompt, &chunks(forced, 1));
        let (_, shared) = logits_of(&m6.device, &model, prompt, &chunks(forced, 8));
        model.mode = RowMode::Independent;
        let (alone, one) = logits_of(&m6.device, &model, prompt, &chunks(forced, 1));
        println!("after {start}: {plain:.1?} a row and {shared:.1?} eight shared, {one:.1?} a row");
        for (name, steps) in [
            ("steps of 8", chunks(forced, 8)),
            ("steps of 3", chunks(forced, 3)),
            ("drafts", drafts(forced)),
            ("trees", trees(forced)),
        ] {
            let (got, time) = logits_of(&m6.device, &model, prompt, &steps);
            let differing = differing(&alone, &got);
            println!("  {name}: {time:.1?} a step, rows that differ: {differing:?}");
            if !differing.is_empty() {
                failed.push((start, name));
            }
        }
    }
    assert!(failed.is_empty(), "other bits: {failed:?}");
}
