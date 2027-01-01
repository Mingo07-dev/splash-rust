//! The whole model on Muse Glimmer's weights, forced along texts for which
//! upstream's teacher-logits tool left the best logits of every row.
//!
//! Run: `SPLASH_RUST_GLIMMER_GGUF=<path> cargo test -p splash-model --release --test glimmer_teacher -- --ignored --nocapture --test-threads=1`,
//! with the files of `scripts/oracle/dump_teacher_logits.py --family glimmer`
//! in `testdata/oracle/glimmer/decode/teacher`, and with `--long` in
//! `testdata/oracle/glimmer/long/teacher`, and with `--draft` in
//! `testdata/oracle/glimmer/draft`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::glimmer::{Glimmer, HIDDEN};
use common::rows::run;
use common::teacher::{Forced, ROWS, Run, TEXTS};
use common::{ids_of, oracle};
use splash_model::glimmer::graph::Model;
use splash_model::selection::RowMode;
use splash_model::target::{TargetModel, TargetScratch};

/// Mean error of a text's best logits in the oracle's own steps (0 when
/// measured: the same bits).
const LOGIT_ERROR: f64 = 1e-4;
/// The same in steps of independent rows, whose tiles are not upstream's (0.077
/// at most when measured). One logit alone may be off by far more (3.1), in rows
/// whose best token is far ahead: upstream's own tile of single rows leaves the
/// same ones off by up to 4.9.
const APART_ERROR: f64 = 0.1;
/// The most that the oracle's best token may lead by in a row where such steps
/// have another (0.132 when measured, in 24 of 5,028 rows).
const NEAR_TIE: f32 = 0.15;

/// The long texts, by the tokens before their last row.
const LONG_TEXTS: [&str; 4] = ["end_4096", "end_8192", "end_32768", "end_131072"];
/// Past those, as far as upstream's tool reads in about half an hour.
const LONGEST_TEXTS: [&str; 1] = ["end_163840"];

/// The model over `glimmer`'s file, whose steps are of a `mode`.
fn load(glimmer: &Glimmer, mode: RowMode) -> Model<'_> {
    let mut model = Model::load(&glimmer.device, &glimmer.file).unwrap();
    model.mode = mode;
    model
}

fn forced<'a>(glimmer: &'a Glimmer, model: &'a Model<'a>) -> Forced<'a, Model<'a>> {
    Forced {
        device: &glimmer.device,
        model,
        folder: "glimmer/",
        rows: ROWS,
    }
}

/// All texts, one by one.
fn force_texts(forced: &Forced<'_, Model<'_>>, bound: f64) -> Run {
    let runs = TEXTS.map(|name| forced.check(&[name], bound));
    let run = runs.into_iter().fold(Run::default(), Run::and);
    let Run { misses, rows, .. } = run;
    println!("{misses} of {rows} rows have another best token");
    run
}

#[test]
#[ignore = "needs Glimmer's GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn forced_texts_leave_the_oracles_logits() {
    let glimmer = Glimmer::open();
    let model = load(&glimmer, RowMode::Shared);
    let forced = forced(&glimmer, &model);
    let run = force_texts(&forced, LOGIT_ERROR);
    assert_eq!(run.misses, 0, "of {} rows", run.rows);
    // Two lanes in the same steps, whose 16 rows take the tiles of 8.
    let run = forced.check(&["text_letter", "text_quicksort"], LOGIT_ERROR);
    assert_eq!(run.misses, 0, "of {} rows", run.rows);
}

#[test]
#[ignore = "needs Glimmer's GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn independent_rows_leave_the_oracles_best_tokens() {
    let glimmer = Glimmer::open();
    let model = load(&glimmer, RowMode::Independent);
    let lead = force_texts(&forced(&glimmer, &model), APART_ERROR).missed_lead;
    assert!(lead <= NEAR_TIE, "another best token, {lead} behind");
}

#[test]
#[ignore = "needs Glimmer's GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn long_texts_leave_the_oracles_logits() {
    check_long(&LONG_TEXTS);
}

#[test]
#[ignore = "needs Glimmer's GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn longest_texts_leave_the_oracles_logits() {
    check_long(&LONGEST_TEXTS);
}

fn check_long(names: &[&str]) {
    let glimmer = Glimmer::open();
    let model = load(&glimmer, RowMode::Shared);
    let run = forced(&glimmer, &model).check_long(names, LOGIT_ERROR);
    assert_eq!(run.misses, 0, "another best token");
}

/// Layers whose streams the draft reads, and the tokens of the prompts after
/// which upstream's tool left them.
const CAPTURED: [u32; 5] = [1, 13, 25, 37, 49];
const STARTS: [usize; 3] = [100, 700, 2040];

#[test]
#[ignore = "needs Glimmer's GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn captured_streams_are_the_oracles_bits() {
    let glimmer = Glimmer::open();
    let device = &glimmer.device;
    let model = load(&glimmer, RowMode::Shared);
    let most = STARTS[2] as u32;
    let ids = ids_of("glimmer/long", STARTS[2]);
    let scratch = model.scratch(device, 1, most, most).unwrap();
    let scratch = model.capturing(device, scratch, &CAPTURED, most).unwrap();
    for start in STARTS {
        let mut states = model.states(device, 1, most).unwrap();
        let step = model.prompt(device, &mut states, 0, &ids[..start], &[]);
        let step = step.unwrap();
        run(device, |g| model.decode(g, &step, &scratch).unwrap());
        let path = format!("{}/glimmer/draft/start_{start}.captures.bf16", oracle());
        let want = std::fs::read(path).expect("upstream's captured rows");
        assert_eq!(want.len(), start * CAPTURED.len() * HIDDEN * 2);
        let rows = scratch.captured().unwrap().view(0, want.len()).unwrap();
        let got: Vec<u8> = rows.read().unwrap();
        let other = got.iter().zip(&want).filter(|(g, w)| g != w).count();
        println!("after {start}: {other} of {} bytes differ", want.len());
        assert_eq!(other, 0, "captures after {start}");
    }
}
