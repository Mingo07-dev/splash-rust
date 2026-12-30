//! The whole model on M6's weights, forced along texts for which upstream's
//! teacher-logits tool left the best logits of every row.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-model --release
//! --test m6_teacher -- --ignored`, with the files of
//! `scripts/oracle/dump_teacher_logits.py` in `testdata/oracle/decode/teacher`,
//! and with `--long` in `testdata/oracle/long/teacher`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::M6;
use common::teacher::{Forced, ROWS, TEXTS};
use splash_model::qwen4::graph::Model;

/// Mean error of a text's best logits in the oracle's own steps (6.2e-6 at
/// most when measured).
const LOGIT_ERROR: f64 = 1e-4;
/// The same with two lanes a step (0.22 when measured): its 16 rows take other
/// kernels than the oracle's 8, which round otherwise.
const TWO_LANE_ERROR: f64 = 0.4;
/// With two lanes, one row in so many may have another best token.
const ROWS_A_MISS: usize = 20;

/// The long texts, by the tokens before their last row.
const LONG_TEXTS: [&str; 6] = [
    "end_4096",
    "end_8192",
    "end_32768",
    "end_131072",
    "end_262144",
    "end_524288",
];

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn forced_texts_leave_the_oracles_logits() {
    let m6 = M6::open();
    let model = Model::load(&m6.device, &m6.file).unwrap();
    let forced = Forced {
        device: &m6.device,
        model: &model,
        folder: "",
        rows: ROWS,
    };
    let runs = TEXTS.map(|name| forced.check(&[name], LOGIT_ERROR));
    let misses: usize = runs.iter().map(|run| run.misses).sum();
    let rows: usize = runs.iter().map(|run| run.rows).sum();
    println!("{misses} of {rows} rows have another best token");
    assert_eq!(misses, 0, "of {rows} rows");
    // Two lanes in the same steps.
    let run = forced.check(&["text_letter", "text_quicksort"], TWO_LANE_ERROR);
    assert!(run.misses * ROWS_A_MISS <= run.rows, "{} rows", run.misses);
    // Prompts past the dense attention's tokens, then rows that select their
    // blocks too.
    let run = forced.check_long(&LONG_TEXTS, LOGIT_ERROR);
    assert_eq!(run.misses, 0, "another best token");
}
