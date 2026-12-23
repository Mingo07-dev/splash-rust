//! The whole model on M6's weights, forced along texts for which upstream's
//! teacher-logits tool left the best logits of every row.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-model --release
//! --test m6_teacher -- --ignored`, with the files of
//! `scripts/oracle/dump_teacher_logits.py` in `testdata/oracle/decode/teacher`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::*;
use serde_json::Value;
use splash_model::qwen4::graph::{Model, States};
use splash_model::reference::argmax;

/// Rows of a step after the prompt's, as the tool forces them.
const ROWS: usize = 8;
/// Mean error of a text's best logits. Steps of other sizes, which only round
/// differently, leave logits as far apart: 0.1 to 0.3 on most rows, up to 0.8
/// where a text repeats itself.
const LOGIT_ERROR: f64 = 0.5;
/// Lead of the oracle's best token under which its second may come first. A
/// second lane in the step, which only batches the experts' rows differently,
/// took 0.48 off a lead.
const NEAR_TIE: f32 = 0.5;

/// A text, and the best logits of its rows from the prompt's last one on.
struct Teacher {
    ids: Vec<u32>,
    prompt: usize,
    /// Token and logit, the best first.
    top: Vec<Vec<(u32, f32)>>,
}

impl Teacher {
    fn read(name: &str) -> Self {
        let folder = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../testdata/oracle/decode/teacher"
        );
        let text = std::fs::read_to_string(format!("{folder}/{name}.json")).expect(name);
        let value: Value = serde_json::from_str(&text).unwrap();
        let id = |v: &Value| v.as_u64().unwrap() as u32;
        let list = |v: &Value| v.as_array().unwrap().clone();
        let pair = |v: &Value| (id(&v[0]), v[1].as_f64().unwrap() as f32);
        let rows = list(&value["rows_data"]);
        Self {
            ids: list(&value["ids"]).iter().map(id).collect(),
            prompt: id(&value["prompt_len"]) as usize,
            top: rows
                .iter()
                .map(|row| list(&row["top"]).iter().map(pair).collect())
                .collect(),
        }
    }
}

/// Forces each text along a lane of its own, all in the same steps.
fn check(m6: &M6, model: &Model, names: &[&str]) {
    let texts: Vec<Teacher> = names.iter().map(|name| Teacher::read(name)).collect();
    let device = &m6.device;
    let lanes: Vec<usize> = (0..texts.len()).collect();
    let scratch = model.scratch(device, lanes.len(), 32).unwrap();
    let most = texts.iter().map(|t| t.ids.len()).max().unwrap();
    let mut states = States::new(device, &model.dims, lanes.len(), most as u32).unwrap();
    let vocabulary = model.dims.vocabulary as usize;

    // The rows of each lane's steps: its prompt, then so many at a time.
    let steps: Vec<Vec<&[u32]>> = texts
        .iter()
        .map(|t| {
            let (prompt, forced) = t.ids[..t.prompt - 1 + t.top.len()].split_at(t.prompt);
            std::iter::once(prompt).chain(forced.chunks(ROWS)).collect()
        })
        .collect();
    let mut logits = vec![Vec::new(); texts.len()];
    for number in 0..steps[0].len() {
        let tokens: Vec<&[u32]> = steps.iter().map(|lane| lane[number]).collect();
        let step = model.step(device, &mut states, &lanes, &tokens).unwrap();
        m6.run(|g| model.decode(g, &step, &scratch).unwrap());
        let paths: Vec<u32> = tokens.iter().map(|t| (1 << t.len()) - 1).collect();
        m6.run(|g| states.accept(device, g, &step, &paths).unwrap());
        let rows: Vec<f32> = scratch.logits.read().unwrap();
        let mut rows = rows.chunks_exact(vocabulary);
        for (logits, tokens) in logits.iter_mut().zip(tokens) {
            logits.extend(rows.by_ref().take(tokens.len()).map(<[f32]>::to_vec));
        }
    }
    for ((name, text), logits) in names.iter().zip(&texts).zip(&logits) {
        check_logits(name, text, &logits[text.prompt - 1..]);
    }
}

/// The oracle's best token in every row, and its best logits closely.
fn check_logits(name: &str, text: &Teacher, rows: &[Vec<f32>]) {
    assert_eq!(rows.len(), text.top.len(), "{name}: rows");
    let mut total = 0.0;
    let mut ties = Vec::new();
    for (row, (logits, top)) in rows.iter().zip(&text.top).enumerate() {
        let errors = top.iter().map(|&(id, want)| logits[id as usize] - want);
        total += f64::from(errors.map(f32::abs).sum::<f32>()) / top.len() as f64;
        let best = argmax(logits);
        if best != top[0].0 {
            let lead = top[0].1 - top[1].1;
            let tie = best == top[1].0 && lead < NEAR_TIE;
            assert!(tie, "{name}, row {row}: {best}, wanted {:?}", &top[..2]);
            ties.push((row, lead));
        }
    }
    let error = total / text.top.len() as f64;
    println!("{name}: logits off by {error}, near-ties lost: {ties:?}");
    assert!(error <= LOGIT_ERROR, "{name}: logits off by {error}");
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn forced_texts_leave_the_oracles_logits() {
    let m6 = M6::open();
    let model = Model::load(&m6.device, &m6.file).unwrap();
    check(&m6, &model, &["text_letter"]);
    check(&m6, &model, &["text_letter", "text_quicksort"]);
}
