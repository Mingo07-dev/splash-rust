//! The whole model on NemoChonk's weights, forced along texts for which
//! iansltx's engine left the best logits of every row.
//!
//! Run: `SPLASH_RUST_NEMO_GGUF=<path> cargo test -p splash-model --release --test nemo_teacher -- --ignored --nocapture --test-threads=1`,
//! with the files of `scripts/oracle/dump_nemo.py decode` in
//! `testdata/oracle/nemo/decode/teacher`, and of `long` in
//! `testdata/oracle/nemo/long/teacher`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::nemo::Nemo;
use common::teacher::{Forced, ROWS, Run, TEXTS};
use splash_model::nemochonk::graph::Model;
use splash_model::selection::RowMode;

/// The largest mean error of a text's best logits (0.210 when measured). The
/// engine is as far from itself, 0.209, when it computes the same rows as the
/// last ones of longer prompts.
const LOGIT_ERROR: f64 = 0.25;
/// The most by which the engine's best token leads where ours is another (0.777
/// when measured, in 66 of 4,788 rows). The engine against itself, as above:
/// 1.95, in 65 of 4,708.
const NEAR_TIE: f32 = 0.8;
/// One row in this many may have another best token.
const ROWS_A_MISS: usize = 60;
/// The same of the long texts, books: 4.96 % of the oracle's own rows there have
/// a second token within 0.1 of the best, and 2.72 % of the short texts'.
const LONG_ROWS_A_MISS: usize = 35;

/// Texts of `long`, by the tokens they end at.
const LONG_TEXTS: [&str; 4] = ["end_4096", "end_8192", "end_32768", "end_131072"];
const LONGEST_TEXTS: [&str; 2] = ["end_262144", "end_524288"];

fn assert_near(run: Run, rows_a_miss: usize) {
    println!(
        "{} of {} rows have another best token, at most {} behind",
        run.misses, run.rows, run.missed_lead
    );
    assert!(
        run.misses * rows_a_miss <= run.rows,
        "too many other best tokens"
    );
    assert!(run.missed_lead <= NEAR_TIE, "no near tie");
}

#[test]
#[ignore = "needs NemoChonk's GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn forced_texts_leave_the_oracles_best_tokens() {
    let nemo = Nemo::open();
    let mut model = Model::load(&nemo.device, &nemo.file).unwrap();
    model.mode = RowMode::Independent;
    let forced = Forced {
        device: &nemo.device,
        model: &model,
        folder: "nemo/",
        rows: ROWS,
    };
    let runs = TEXTS.map(|name| forced.check(&[name], LOGIT_ERROR));
    assert_near(runs.into_iter().fold(Run::default(), Run::and), ROWS_A_MISS);
}

/// Windows of up to 128K tokens, most of whose keys the attention leaves out.
#[test]
#[ignore = "needs NemoChonk's GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn long_texts_leave_the_oracles_best_tokens() {
    check_long(&LONG_TEXTS);
}

/// The same to the most tokens the family is offered with, by the user's choice
/// though it fails: on 2026-12-31 our best token was another in 17 of these 514
/// rows, and 14 may be (the leads were at most 0.459, the mean errors 0.071 and 0.086).
/// The engine against itself, with the last 256 rows before them one by one:
/// 12, at most 0.142; with its whole prompt in chunks of 256 rows, not 512: 22,
/// at most 0.459. Our layers were near the CPU on the real state in nine of the
/// 17 rows; the other eight, and a slow drift of the recurrent state over the
/// prompt, were not looked into.
#[test]
#[ignore = "misses its bar; needs NemoChonk's GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn longest_texts_leave_the_oracles_best_tokens() {
    check_long(&LONGEST_TEXTS);
}

fn check_long(names: &[&str]) {
    let nemo = Nemo::open();
    let mut model = Model::load(&nemo.device, &nemo.file).unwrap();
    model.mode = RowMode::Independent;
    let forced = Forced {
        device: &nemo.device,
        model: &model,
        folder: "nemo/",
        rows: ROWS,
    };
    assert_near(forced.check_long(names, LOGIT_ERROR), LONG_ROWS_A_MISS);
}
