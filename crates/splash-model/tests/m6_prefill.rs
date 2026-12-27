//! How fast a prompt goes in, at 2K to 128K tokens. A measurement: only the
//! commands' success is checked, since the speed depends on the machine.
//!
//! Run, with nothing else on the GPU: `SPLASH_RUST_M6_GGUF=<path> cargo test
//! -p splash-model --release --test m6_prefill -- --ignored --nocapture`,
//! with the ids of `scripts/oracle/dump_long.py` in `testdata/oracle/long`.
//! `scripts/oracle/time_prefill.py` times splash-m1 on the same ids.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::time::{Duration, Instant};

use splash_gguf::GgufFile;
use splash_metal::{CommandGraph, Device, Running, SubmitOptions};
use splash_model::ops::MAX_PROMPT_ROWS;
use splash_model::qwen4::graph::{Model, States};
use splash_model::target::TargetModel;

/// Tokens of a prompt, and how many times it is timed.
const RUNS: [(usize, usize); 4] = [(2048, 5), (8192, 3), (32_768, 2), (131_072, 2)];
/// Commands of a printed stretch: 16K tokens.
const STRETCH: usize = 8;
const IDS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/oracle/long/ids.u32"
);

/// Time a prompt takes, and each of its commands on the GPU. As the engine
/// does, each is started while the one before it runs.
fn time(device: &Device, model: &Model, ids: &[u32]) -> (Duration, Vec<Duration>) {
    let tokens = ids.len() as u32;
    let rows = tokens.min(MAX_PROMPT_ROWS);
    let scratch = model.scratch(device, 1, rows, tokens).unwrap();
    let mut states = States::new(device, &model.dims, 1, tokens).unwrap();
    let mut gpu = Vec::new();
    let mut running: Option<Running> = None;
    let start = Instant::now();
    for ids in ids.chunks(rows as usize) {
        let step = model.prompt(device, &mut states, 0, ids).unwrap();
        let mut graph = CommandGraph::new();
        model.decode(&mut graph, &step, &scratch).unwrap();
        let next = device.start(graph, SubmitOptions::default()).unwrap();
        states.keep_prompt(&step);
        if let Some(before) = running.replace(next) {
            gpu.push(before.wait().unwrap().gpu_time);
        }
    }
    gpu.extend(running.map(|last| last.wait().unwrap().gpu_time));
    (start.elapsed(), gpu)
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn prompts_of_2k_to_128k_tokens_are_timed() {
    let path = std::env::var("SPLASH_RUST_M6_GGUF").expect("set SPLASH_RUST_M6_GGUF");
    let file = GgufFile::open(&path).expect("the M6 GGUF opens");
    let bytes = std::fs::read(IDS).expect("the ids of dump_long.py");
    let ids = bytes.as_chunks().0.iter().map(|&id| u32::from_le_bytes(id));
    let ids: Vec<u32> = ids.collect();

    let device = Device::new().unwrap();
    let model = Model::load(&device, &file).unwrap();
    // The first command pages the weights in.
    time(&device, &model, &ids[..64]);
    for (tokens, runs) in RUNS {
        for _ in 0..runs {
            let (all, steps) = time(&device, &model, &ids[..tokens]);
            let gpu: Duration = steps.iter().sum();
            let rate = tokens as f64 / all.as_secs_f64();
            println!("{tokens} tokens: {rate:.0} tok/s, {all:.2?}, {gpu:.2?} on the GPU");
            for (number, steps) in steps.chunks(STRETCH).enumerate() {
                let gpu: Vec<u128> = steps.iter().map(Duration::as_millis).collect();
                println!("  from {}: {gpu:?} ms", number * STRETCH * tokens.min(2048));
            }
        }
    }
}
