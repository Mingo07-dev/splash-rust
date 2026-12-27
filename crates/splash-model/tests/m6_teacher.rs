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

use std::time::Duration;

use common::*;
use serde_json::Value;
use splash_metal::CommandGraph;
use splash_model::ops::MAX_PROMPT_ROWS;
use splash_model::qwen4::graph::{Model, States};
use splash_model::reference::argmax;
use splash_model::target::TargetModel;

/// The most rows of a prompt, which takes one step.
const PROMPT_ROWS: usize = 512;
/// Rows of a step after the prompt's, as the tool forces them.
const ROWS: usize = 8;
/// Mean error of a text's best logits in the oracle's own steps (6.2e-6 at
/// most when measured).
const LOGIT_ERROR: f64 = 1e-4;
/// The same with two lanes a step (0.22 when measured): its 16 rows take other
/// kernels than the oracle's 8, which round otherwise.
const TWO_LANE_ERROR: f64 = 0.4;
/// With two lanes, one row in so many may have another best token.
const ROWS_A_MISS: usize = 20;
/// What macOS may give a command buffer, with room to spare.
const LONGEST_BUFFER: Duration = Duration::from_secs(2);

/// The long texts, by the tokens before their last row.
const LONG_TEXTS: [&str; 6] = [
    "end_4096",
    "end_8192",
    "end_32768",
    "end_131072",
    "end_262144",
    "end_524288",
];
/// Every text of the oracle.
const TEXTS: [&str; 20] = [
    "chat_canary_think",
    "chat_code_rust",
    "chat_explain_it",
    "chat_history_en",
    "chat_history_zh",
    "chat_math_think",
    "chat_multiturn",
    "chat_poem_sea",
    "chat_sql_joins",
    "chat_story_en",
    "chat_system_list",
    "chat_trip_think",
    "text_count",
    "text_fiaba_it",
    "text_html",
    "text_industrial",
    "text_json",
    "text_letter",
    "text_quicksort",
    "text_recipe",
];

/// A text, and the best logits of its rows from the prompt's last one on.
struct Teacher {
    ids: Vec<u32>,
    prompt: usize,
    /// Token and logit, the best first.
    top: Vec<Vec<(u32, f32)>>,
}

impl Teacher {
    /// A text of the oracle's `set`.
    fn read(set: &str, name: &str) -> Self {
        let oracle = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/oracle");
        let path = format!("{oracle}/{set}/teacher/{name}.json");
        let text = std::fs::read_to_string(path).expect(name);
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

/// How many rows were compared, and how many had another best token.
#[derive(Default)]
struct Run {
    rows: usize,
    misses: usize,
}

/// Forces each text along a lane of its own after its prompt, all in the same
/// steps.
fn check(m6: &M6, model: &Model, names: &[&str], bound: f64) -> Run {
    let texts: Vec<Teacher> = names
        .iter()
        .map(|name| Teacher::read("decode", name))
        .collect();
    let device = &m6.device;
    let lanes: Vec<usize> = (0..texts.len()).collect();
    let most = texts.iter().map(|t| t.ids.len()).max().unwrap() as u32;
    let scratch = model
        .scratch(device, lanes.len(), PROMPT_ROWS as u32, most)
        .unwrap();
    let mut states = States::new(device, &model.dims, lanes.len(), most).unwrap();
    let vocabulary = model.dims.vocabulary as usize;

    let mut logits = vec![Vec::new(); texts.len()];
    let mut steps: Vec<Vec<&[u32]>> = Vec::new();
    for (lane, text) in texts.iter().enumerate() {
        let (prompt, forced) = text.ids[..text.prompt - 1 + text.top.len()].split_at(text.prompt);
        let step = model.prompt(device, &mut states, lane, prompt).unwrap();
        m6.run(|g| model.decode(g, &step, &scratch).unwrap());
        states.keep_prompt(&step);
        let last = scratch.logits.view(0, vocabulary * size_of::<f32>());
        logits[lane].push(last.unwrap().read::<f32>().unwrap());
        steps.push(forced.chunks(ROWS).collect());
    }
    // Texts forced together need equally many steps.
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
    let mut run = Run::default();
    for ((name, text), logits) in names.iter().zip(&texts).zip(&logits) {
        run.rows += text.top.len();
        run.misses += check_logits(name, text, logits, bound);
    }
    run
}

/// The oracle's best logits within `bound`; the rows with another best token.
fn check_logits(name: &str, text: &Teacher, rows: &[Vec<f32>], bound: f64) -> usize {
    assert_eq!(rows.len(), text.top.len(), "{name}: rows");
    let mut total = 0.0;
    let mut misses = Vec::new();
    for (row, (logits, top)) in rows.iter().zip(&text.top).enumerate() {
        let errors = top.iter().map(|&(id, want)| logits[id as usize] - want);
        total += f64::from(errors.map(f32::abs).sum::<f32>()) / top.len() as f64;
        if argmax(logits) != top[0].0 {
            misses.push((row, top[0].1 - top[1].1));
        }
    }
    let error = total / rows.len() as f64;
    println!("{name}: logits off by {error}, other best tokens (row, lead): {misses:?}");
    assert!(error <= bound, "{name}: logits off by {error}");
    misses.len()
}

/// Prompts past the dense attention's tokens, then their rows in decode steps
/// as the tool forces them, which select their blocks too.
fn check_long_texts(m6: &M6, model: &Model) {
    let device = &m6.device;
    let vocabulary = model.dims.vocabulary as usize;
    for name in LONG_TEXTS {
        let text = Teacher::read("long", name);
        let ids = &text.ids[..text.prompt - 1 + text.top.len()];
        let (prompt, forced) = ids.split_at(text.prompt);
        let tokens = ids.len() as u32;
        let scratch = model.scratch(device, 1, MAX_PROMPT_ROWS, tokens).unwrap();
        let mut states = States::new(device, &model.dims, 1, tokens).unwrap();
        let (mut time, mut longest) = (Duration::ZERO, Duration::ZERO);
        for chunk in prompt.chunks(MAX_PROMPT_ROWS as usize) {
            let step = model.prompt(device, &mut states, 0, chunk).unwrap();
            let mut graph = CommandGraph::new();
            model.decode(&mut graph, &step, &scratch).unwrap();
            let report = device.run(&graph).unwrap();
            time += report.wall_time;
            longest = longest.max(report.longest_buffer);
            states.keep_prompt(&step);
        }
        println!(
            "{name}: {} prompt rows in {time:.1?}, {:.0} a second, a command buffer at most {longest:.1?}, {:.1} GB allocated",
            prompt.len(),
            prompt.len() as f64 / time.as_secs_f64(),
            device.allocated_size() as f64 / 1e9,
        );
        assert!(longest < LONGEST_BUFFER, "{name}: {longest:?}");
        let read = |rows: usize| -> Vec<Vec<f32>> {
            let bytes = rows * vocabulary * size_of::<f32>();
            let logits: Vec<f32> = scratch.logits.view(0, bytes).unwrap().read().unwrap();
            logits
                .chunks_exact(vocabulary)
                .map(<[f32]>::to_vec)
                .collect()
        };
        let mut logits = read(1);
        for tokens in forced.chunks(ROWS) {
            let step = model.step(device, &mut states, &[0], &[tokens]).unwrap();
            m6.run(|g| model.decode(g, &step, &scratch).unwrap());
            let path = (1 << tokens.len()) - 1;
            m6.run(|g| states.accept(device, g, &step, &[path]).unwrap());
            logits.extend(read(tokens.len()));
        }
        let misses = check_logits(name, &text, &logits, LOGIT_ERROR);
        assert_eq!(misses, 0, "{name}: another best token");
    }
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn forced_texts_leave_the_oracles_logits() {
    let m6 = M6::open();
    let model = Model::load(&m6.device, &m6.file).unwrap();
    let runs = TEXTS.map(|name| check(&m6, &model, &[name], LOGIT_ERROR));
    let misses: usize = runs.iter().map(|run| run.misses).sum();
    let rows: usize = runs.iter().map(|run| run.rows).sum();
    println!("{misses} of {rows} rows have another best token");
    assert_eq!(misses, 0, "of {rows} rows");
    // Two lanes in the same steps.
    let run = check(
        &m6,
        &model,
        &["text_letter", "text_quicksort"],
        TWO_LANE_ERROR,
    );
    assert!(run.misses * ROWS_A_MISS <= run.rows, "{} rows", run.misses);
    check_long_texts(&m6, &model);
}
