//! How long a prompt takes to go in.

use std::time::{Duration, Instant};

use splash_metal::{CommandGraph, Device, Running, SubmitOptions};
use splash_model::target::{TargetModel, TargetStates};

use super::steps::logits_row;

/// A prompt that went in.
pub struct Prefill {
    pub time: Duration,
    /// The GPU's of each of its commands.
    pub steps: Vec<Duration>,
    /// After its last token.
    pub logits: Vec<f32>,
}

/// Takes in `ids`, `rows` a step. As the engine does, each step is started
/// while the one before it runs.
pub fn prefill<M: TargetModel>(device: &Device, model: &M, ids: &[u32], rows: u32) -> Prefill {
    let tokens = ids.len() as u32;
    let rows = tokens.min(rows);
    let scratch = model.scratch(device, 1, rows, tokens).unwrap();
    let mut states = model.states(device, 1, tokens).unwrap();
    let mut steps = Vec::new();
    let mut running: Option<Running> = None;
    let start = Instant::now();
    for ids in ids.chunks(rows as usize) {
        let step = model.prompt(device, &mut states, 0, ids, &[]).unwrap();
        let mut graph = CommandGraph::new();
        model.decode(&mut graph, &step, &scratch).unwrap();
        let next = device.start(graph, SubmitOptions::default()).unwrap();
        states.keep_prompt(&step);
        if let Some(before) = running.replace(next) {
            steps.push(before.wait().unwrap().gpu_time);
        }
    }
    steps.extend(running.map(|last| last.wait().unwrap().gpu_time));
    Prefill {
        time: start.elapsed(),
        steps,
        logits: logits_row(model, &scratch, 0),
    }
}

impl Prefill {
    pub fn print(&self, tokens: usize) {
        let gpu: Duration = self.steps.iter().sum();
        let rate = tokens as f64 / self.time.as_secs_f64();
        let time = self.time;
        println!("{tokens} tokens: {rate:.1} tok/s, {time:.2?}, {gpu:.2?} on the GPU");
    }
}
