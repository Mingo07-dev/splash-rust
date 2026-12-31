//! The oracle's texts, for the tests that decode them.

#![allow(dead_code, reason = "each test file uses a part of this")]

pub mod drawn;
pub mod free;
pub mod needle;
pub mod pictures;
pub mod resume;

use std::ops::ControlFlow;
use std::path::Path;
use std::time::Instant;

use serde_json::Value;
use splash_engine::decode::{Sequence, generate};
use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_model::draft::Draft;
use splash_model::glimmer::graph::Model as Glimmer;
use splash_model::model_file::ModelFile;
use splash_model::nemochonk::graph::Model as NemoChonk;
use splash_model::qwen4::graph::Model;
use splash_model::selection::RowMode;
use splash_model::target::TargetModel;

/// Where the scripts of `scripts/oracle` leave what they are asked for: a
/// folder of its own (`SPLASH_RUST_ORACLE`) for another file of a family than
/// the usual one.
fn folder() -> String {
    let usual = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/oracle");
    std::env::var("SPLASH_RUST_ORACLE").unwrap_or_else(|_| usual.to_owned())
}

/// Tokens after each prompt whose decoding is timed.
pub const COUNT: usize = 257;

/// A prompt, and the tokens splash-m1 served after it.
pub struct Text {
    pub name: String,
    pub prompt: Vec<u32>,
    pub after: Vec<u32>,
}

/// M6's texts of `scripts/oracle/dump_teacher_logits.py`.
pub fn teacher() -> Vec<(Text, Value)> {
    teacher_of("decode")
}

/// The texts of `scripts/oracle/dump_teacher_logits.py` in `set` by name, each
/// with its whole file.
pub fn teacher_of(set: &str) -> Vec<(Text, Value)> {
    let folder = format!("{}/{set}/teacher", folder());
    let entries = std::fs::read_dir(folder).expect("the oracle's texts");
    let mut paths: Vec<_> = entries.map(|entry| entry.unwrap().path()).collect();
    paths.retain(|path| !path.ends_with("summary.json"));
    paths.sort();
    assert!(!paths.is_empty(), "no texts");
    let text = |path: std::path::PathBuf| {
        let file = std::fs::read_to_string(&path).unwrap();
        let value: Value = serde_json::from_str(&file).unwrap();
        let mut prompt = ids(&value["ids"]);
        let after = prompt.split_off(value["prompt_len"].as_u64().unwrap() as usize);
        let name = path.file_stem().unwrap().to_str().unwrap().to_owned();
        let text = Text {
            name,
            prompt,
            after,
        };
        (text, value)
    };
    paths.into_iter().map(text).collect()
}

/// M6's texts of `scripts/oracle/dump_long.py`, whose rows all select their
/// blocks.
pub fn long() -> Vec<Text> {
    streams("long")
}

/// The texts of `scripts/oracle/dump_use.py`: 4K to 16K tokens like those of
/// real use.
pub fn in_use() -> Vec<Text> {
    streams("use")
}

/// The streams in `set` by name.
pub fn streams(set: &str) -> Vec<Text> {
    let path = format!("{}/{set}/streams.json", folder());
    let text = std::fs::read_to_string(path).expect("the oracle's streams");
    let value: Value = serde_json::from_str(&text).unwrap();
    let streams = value["streams"].as_array().unwrap();
    assert!(!streams.is_empty(), "no streams of {set}");
    let text = |stream: &Value| Text {
        name: stream["name"].as_str().unwrap().to_owned(),
        prompt: ids(&stream["prompt_tokens"]),
        after: ids(&stream["tokens"]),
    };
    streams.iter().map(text).collect()
}

/// The ids of the long text of `set`.
pub fn long_ids(set: &str) -> Vec<u32> {
    let bytes = std::fs::read(format!("{}/{set}/ids.u32", folder())).expect("the oracle's ids");
    let ids = bytes.as_chunks().0.iter().map(|&id| u32::from_le_bytes(id));
    ids.collect()
}

fn ids(list: &Value) -> Vec<u32> {
    serde_json::from_value(list.clone()).unwrap()
}

/// How many tokens two streams share before they part.
pub fn shared(got: &[u32], want: &[u32]) -> usize {
    got.iter().zip(want).take_while(|(g, w)| g == w).count()
}

/// What a run left.
pub struct Run {
    pub tokens: Vec<u32>,
    /// Tokens a second after the first.
    pub speed: f64,
    /// Tokens a step after the prompt.
    pub a_step: f64,
}

impl Run {
    /// Milliseconds a step.
    fn cycle(&self) -> f64 {
        1e3 * self.a_step / self.speed
    }
}

/// Decodes `count` tokens after `prompt`.
pub fn run<M: TargetModel>(mut sequence: Sequence<'_, M>, prompt: &[u32], count: usize) -> Run {
    let (mut tokens, mut steps, mut first) = (Vec::new(), 0, None);
    let feed = |tokens: &[u32]| {
        steps += 1;
        sequence.feed(tokens)
    };
    let emit = |token| {
        first.get_or_insert_with(Instant::now);
        tokens.push(token);
        ControlFlow::Continue(())
    };
    generate(prompt, count, &[], feed, emit).unwrap();
    let later = (tokens.len() - 1) as f64;
    Run {
        speed: later / first.unwrap().elapsed().as_secs_f64(),
        a_step: later / f64::from(steps - 1),
        tokens,
    }
}

/// The mean speed of `runs`, to print.
pub fn mean(runs: &[Run]) -> String {
    let mean = |of: fn(&Run) -> f64| runs.iter().map(of).sum::<f64>() / runs.len() as f64;
    let (speed, a_step) = (mean(|run| run.speed), mean(|run| run.a_step));
    let cycle = mean(Run::cycle);
    format!("{speed:.1} tokens/s, {a_step:.2} a step of {cycle:.1} ms")
}

pub fn m6() -> GgufFile {
    let path = std::env::var("SPLASH_RUST_M6_GGUF").expect("set SPLASH_RUST_M6_GGUF");
    GgufFile::open(&path).expect("the M6 GGUF opens")
}

/// Glimmer's GGUF or the folder of its checkpoint.
pub fn glimmer() -> ModelFile {
    let path = std::env::var("SPLASH_RUST_GLIMMER_GGUF").expect("set SPLASH_RUST_GLIMMER_GGUF");
    ModelFile::open(&path).expect("Glimmer's file opens")
}

/// Glimmer, as it decodes one sequence.
pub fn load_glimmer<'a>(device: &Device, file: &'a ModelFile) -> Glimmer<'a> {
    let mut model = Glimmer::load(device, file).unwrap();
    model.mode = RowMode::Independent;
    model
}

pub fn nemo() -> GgufFile {
    let path = std::env::var("SPLASH_RUST_NEMO_GGUF").expect("set SPLASH_RUST_NEMO_GGUF");
    GgufFile::open(&path).expect("NemoChonk's GGUF opens")
}

/// NemoChonk, as it decodes one sequence.
pub fn load_nemo<'a>(device: &Device, file: &'a GgufFile) -> NemoChonk<'a> {
    let mut model = NemoChonk::load(device, file).unwrap();
    model.mode = RowMode::Independent;
    model
}

/// NemoChonk's draft, made for `model`, the one in `file`.
pub fn nemo_draft(device: &Device, file: &GgufFile, model: &NemoChonk<'_>) -> Draft {
    let folder = std::env::var("SPLASH_RUST_NEMO_DRAFT").expect("set SPLASH_RUST_NEMO_DRAFT");
    Draft::load(device, Path::new(&folder), file, model).unwrap()
}

/// Glimmer's draft, made for `model`.
pub fn glimmer_draft(device: &Device, model: &Glimmer<'_>) -> Draft {
    let folder = std::env::var("SPLASH_RUST_GLIMMER_DRAFT").expect("set SPLASH_RUST_GLIMMER_DRAFT");
    Draft::with_heads(device, Path::new(&folder), model, Vec::new()).unwrap()
}

/// M6 and its draft, as they decode one sequence.
pub fn load<'a>(device: &Device, file: &'a GgufFile) -> (Model<'a>, Draft) {
    let folder = std::env::var("SPLASH_RUST_DRAFT").expect("set SPLASH_RUST_DRAFT");
    let mut model = Model::load(device, file).unwrap();
    model.mode = RowMode::Independent;
    let draft = Draft::load(device, Path::new(&folder), file, &model).unwrap();
    (model, draft)
}

/// Decodes `count` tokens after a text with the draft and without, prints how
/// fast, and says where the two part if they do. splash-m1's stream may part from
/// both at near ties, as its rows round with their neighbours: that is only
/// printed.
pub fn compare<M: TargetModel>(
    device: &Device,
    model: &M,
    draft: &Draft,
    text: &Text,
    count: usize,
) -> (Run, Option<String>) {
    let Text {
        name,
        prompt,
        after,
    } = text;
    let room = (prompt.len() + count) as u32;
    let sequence = || Sequence::new(device, model, room).unwrap();
    let plain = run(sequence(), prompt, count);
    let drafted = run(sequence().with_draft(draft).unwrap(), prompt, count);
    println!(
        "{name} ({}): {:.1} tokens/s, {:.2} a step of {:.1} ms (without {:.1}); \
         splash-m1's first {} of {}",
        prompt.len(),
        drafted.speed,
        drafted.a_step,
        drafted.cycle(),
        plain.speed,
        shared(&drafted.tokens, after),
        after.len().min(count),
    );
    let same = shared(&drafted.tokens, &plain.tokens);
    let parts = (same < count).then(|| format!("{name} after {same} tokens"));
    (drafted, parts)
}
