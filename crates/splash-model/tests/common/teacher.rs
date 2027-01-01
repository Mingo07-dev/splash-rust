//! Texts for whose rows upstream's teacher-logits tool left the best logits,
//! and a model forced along them.

use std::time::Duration;

use serde_json::Value;
use splash_metal::{CommandGraph, Device};
use splash_model::ops::{MAX_PROMPT_ROWS, Tree};
use splash_model::reference::argmax;
use splash_model::target::{TargetModel, TargetScratch, TargetStates};

use super::oracle;
use super::rows::run;

/// The most rows of a prompt, which takes one step.
const PROMPT_ROWS: usize = 512;
/// Rows of a step after the prompt's, as upstream's tool forces them.
pub const ROWS: usize = 8;
/// What macOS may give a command buffer, with room to spare.
const LONGEST_BUFFER: Duration = Duration::from_secs(2);

/// Every text of the oracle.
pub const TEXTS: [&str; 20] = [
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
        let path = format!("{}/{set}/teacher/{name}.json", oracle());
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

/// Rows compared with the oracle's.
#[derive(Clone, Copy, Default)]
pub struct Run {
    pub rows: usize,
    /// Rows with another best token.
    pub misses: usize,
    /// The most by which the oracle's best token leads in such a row.
    pub missed_lead: f32,
    /// The largest error of one of the oracle's best logits.
    pub largest: f32,
}

impl Run {
    pub fn and(self, other: Self) -> Self {
        Self {
            rows: self.rows + other.rows,
            misses: self.misses + other.misses,
            missed_lead: self.missed_lead.max(other.missed_lead),
            largest: self.largest.max(other.largest),
        }
    }
}

/// A model, and the folder of the oracle with its family's texts.
pub struct Forced<'a, M> {
    pub device: &'a Device,
    pub model: &'a M,
    /// Ahead of the names of the sets.
    pub folder: &'a str,
    /// Rows of a step after the prompt's.
    pub rows: usize,
}

impl<M: TargetModel> Forced<'_, M> {
    /// Forces each text along a lane of its own after its prompt, all in the
    /// same steps.
    pub fn check(&self, names: &[&str], bound: f64) -> Run {
        let set = format!("{}decode", self.folder);
        let read = |name: &&str| Teacher::read(&set, name);
        let texts: Vec<Teacher> = names.iter().map(read).collect();
        let (device, model) = (self.device, self.model);
        let lanes: Vec<usize> = (0..texts.len()).collect();
        let most = texts.iter().map(|t| t.ids.len()).max().unwrap() as u32;
        let scratch = model.scratch(device, lanes.len(), PROMPT_ROWS as u32, most);
        let scratch = scratch.unwrap();
        let mut states = model.states(device, lanes.len(), most).unwrap();

        let mut logits = vec![Vec::new(); texts.len()];
        let mut steps: Vec<Vec<&[u32]>> = Vec::new();
        for (lane, text) in texts.iter().enumerate() {
            let (prompt, forced) =
                text.ids[..text.prompt - 1 + text.top.len()].split_at(text.prompt);
            let step = model
                .prompt(device, &mut states, lane, prompt, &[])
                .unwrap();
            run(device, |g| model.decode(g, &step, &scratch).unwrap());
            states.keep_prompt(&step);
            logits[lane].extend(self.logits(&scratch, 1));
            steps.push(forced.chunks(self.rows).collect());
        }
        // Texts forced together need equally many steps.
        for number in 0..steps[0].len() {
            let tokens: Vec<&[u32]> = steps.iter().map(|lane| lane[number]).collect();
            self.force(&mut states, &scratch, &lanes, &tokens);
            let count = tokens.iter().map(|t| t.len()).sum();
            let mut rows = self.logits(&scratch, count).into_iter();
            for (logits, tokens) in logits.iter_mut().zip(tokens) {
                logits.extend(rows.by_ref().take(tokens.len()));
            }
        }
        let texts = names.iter().zip(&texts).zip(&logits);
        let runs = texts.map(|((name, text), logits)| check_logits(name, text, logits, bound));
        runs.fold(Run::default(), Run::and)
    }

    /// The long texts of these names, whose prompts take several steps: no
    /// command buffer may hold the GPU for long.
    pub fn check_long(&self, names: &[&str], bound: f64) -> Run {
        let (device, model) = (self.device, self.model);
        let mut all = Run::default();
        for name in names {
            let text = Teacher::read(&format!("{}long", self.folder), name);
            let ids = &text.ids[..text.prompt - 1 + text.top.len()];
            let (prompt, forced) = ids.split_at(text.prompt);
            let tokens = ids.len() as u32;
            let scratch = model.scratch(device, 1, MAX_PROMPT_ROWS, tokens).unwrap();
            let mut states = model.states(device, 1, tokens).unwrap();
            let (mut time, mut longest) = (Duration::ZERO, Duration::ZERO);
            for chunk in prompt.chunks(MAX_PROMPT_ROWS as usize) {
                let step = model.prompt(device, &mut states, 0, chunk, &[]).unwrap();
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
            let mut logits = self.logits(&scratch, 1);
            for tokens in forced.chunks(self.rows) {
                self.force(&mut states, &scratch, &[0], &[tokens]);
                logits.extend(self.logits(&scratch, tokens.len()));
            }
            all = all.and(check_logits(name, &text, &logits, bound));
        }
        all
    }

    /// Runs the next step of `lanes` and keeps all its rows.
    fn force(
        &self,
        states: &mut M::States,
        scratch: &M::Scratch,
        lanes: &[usize],
        tokens: &[&[u32]],
    ) {
        let (device, model) = (self.device, self.model);
        let chain = |tokens: &&[u32]| Tree::chain(tokens.len() as u32).unwrap();
        let trees: Vec<Tree> = tokens.iter().map(chain).collect();
        let step = model.step_trees(device, states, lanes, tokens, &trees);
        let step = step.unwrap();
        run(device, |g| model.decode(g, &step, scratch).unwrap());
        let paths: Vec<u32> = tokens.iter().map(|t| (1 << t.len()) - 1).collect();
        run(device, |g| states.accept(device, g, &step, &paths).unwrap());
    }

    /// The first `rows` rows of logits.
    fn logits(&self, scratch: &M::Scratch, rows: usize) -> Vec<Vec<f32>> {
        let vocabulary = self.model.sizes().vocabulary as usize;
        let bytes = rows * vocabulary * size_of::<f32>();
        let logits: Vec<f32> = scratch.logits().view(0, bytes).unwrap().read().unwrap();
        logits
            .chunks_exact(vocabulary)
            .map(<[f32]>::to_vec)
            .collect()
    }
}

/// The oracle's best logits, which must be within `bound` in the mean.
fn check_logits(name: &str, text: &Teacher, rows: &[Vec<f32>], bound: f64) -> Run {
    assert_eq!(rows.len(), text.top.len(), "{name}: rows");
    let (mut total, mut largest) = (0.0, 0.0f32);
    let mut misses = Vec::new();
    for (row, (logits, top)) in rows.iter().zip(&text.top).enumerate() {
        let errors = top.iter().map(|&(id, want)| logits[id as usize] - want);
        let errors: Vec<f32> = errors.map(f32::abs).collect();
        total += f64::from(errors.iter().sum::<f32>()) / top.len() as f64;
        largest = errors.into_iter().fold(largest, f32::max);
        if argmax(logits) != top[0].0 {
            misses.push((row, top[0].1 - top[1].1));
        }
    }
    let error = total / rows.len() as f64;
    println!(
        "{name}: logits off by {error}, at most {largest}, other best tokens (row, lead): {misses:?}"
    );
    assert!(error <= bound, "{name}: logits off by {error}");
    Run {
        rows: rows.len(),
        misses: misses.len(),
        missed_lead: misses.iter().map(|miss| miss.1).fold(0.0, f32::max),
        largest,
    }
}
