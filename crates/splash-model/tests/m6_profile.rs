//! Where the GPU's time of a drafted cycle goes: the verify step and the
//! draft's passes, kernel by kernel.
//!
//! Run with nothing else on the GPU: `SPLASH_RUST_DRAFT=<folder>
//! SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-model --release
//! --test m6_profile -- --ignored --nocapture`, with the ids of
//! `scripts/oracle/dump_long.py` in `testdata/oracle/long`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use common::*;
use splash_metal::{CommandGraph, Device, Grid, Size3};
use splash_model::draft::Draft;
use splash_model::ops::MAX_PROMPT_ROWS;
use splash_model::qwen4::graph::{Model, States};
use splash_model::selection::RowMode;
use splash_model::target::TargetModel;

/// Tokens before the cycle.
const STARTS: [usize; 2] = [200, 6000];
/// Rows of the verify steps, up to a whole chain's, and those a cycle keeps on
/// average.
const ROWS: [usize; 3] = [1, 3, 8];
const KEPT: usize = 4;
/// Runs of a graph, of which the fastest counts.
const RUNS: usize = 5;
/// Kernels a table lists.
const LISTED: usize = 40;

fn milliseconds(time: Duration) -> f64 {
    time.as_secs_f64() * 1e3
}

/// Prints what the graph `build` makes takes, whole and by kernel and grid.
fn profile(device: &Device, name: &str, build: impl Fn(&mut CommandGraph)) {
    let started = Instant::now();
    let mut graph = CommandGraph::new();
    build(&mut graph);
    let built = started.elapsed();
    let reports = (0..RUNS).map(|_| device.run(&graph).unwrap());
    let best = reports.min_by_key(|r| r.gpu_time).unwrap();
    let times = device.profile(&graph).unwrap();
    let mut kernels: HashMap<String, (usize, Duration)> = HashMap::new();
    for (dispatch, &time) in graph.dispatches().iter().zip(&times) {
        let grid = match dispatch.grid {
            Grid::Threadgroups(Size3 { x, y, z }) => format!("{x}x{y}x{z}"),
            Grid::Indirect { .. } => "indirect".into(),
        };
        let kernel = format!("{} {grid}", dispatch.pipeline.name);
        let of_kernel = kernels.entry(kernel).or_default();
        *of_kernel = (of_kernel.0 + 1, of_kernel.1 + time);
    }
    println!(
        "\n{name}: {} dispatches, {:.2} ms on the GPU, {:.2} ms waited, {:.2} ms to build; \
         {:.2} ms dispatch by dispatch",
        graph.len(),
        milliseconds(best.gpu_time),
        milliseconds(best.wall_time),
        milliseconds(built),
        milliseconds(times.iter().sum()),
    );
    let mut kernels: Vec<_> = kernels.into_iter().collect();
    kernels.sort_by_key(|(_, (_, time))| std::cmp::Reverse(*time));
    for (kernel, (count, time)) in kernels.into_iter().take(LISTED) {
        println!("  {:6.2} ms {count:5} {kernel}", milliseconds(time));
    }
}

#[test]
#[ignore = "needs the draft (SPLASH_RUST_DRAFT) and the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn a_cycles_time_by_kernel() {
    let m6 = M6::open();
    let device = &m6.device;
    let folder = PathBuf::from(std::env::var("SPLASH_RUST_DRAFT").expect("set SPLASH_RUST_DRAFT"));
    let mut model = Model::load(device, &m6.file).unwrap();
    let draft = Draft::load(device, &folder, &m6.file, &model).unwrap();
    let most = ROWS[ROWS.len() - 1];
    let ids = oracle_ids(STARTS[1] + most);
    for start in STARTS {
        for mode in [RowMode::Shared, RowMode::Independent] {
            model.mode = mode;
            let tokens = (start + most) as u32;
            let scratch = model.scratch(device, 1, MAX_PROMPT_ROWS, tokens).unwrap();
            let layers = &draft.dims.captured_layers;
            let scratch = model
                .capturing(device, scratch, layers, MAX_PROMPT_ROWS)
                .unwrap();
            let mut states = States::new(device, &model.dims, 1, tokens).unwrap();
            for chunk in ids[..start].chunks(MAX_PROMPT_ROWS as usize) {
                let step = model.prompt(device, &mut states, 0, chunk).unwrap();
                m6.run(|g| model.decode(g, &step, &scratch).unwrap());
                states.keep_prompt(&step);
            }
            for rows in ROWS {
                let next = &ids[start..][..rows];
                let step = model.step(device, &mut states, &[0], &[next]).unwrap();
                let name = format!("verify of {rows} rows after {start}, {mode:?}");
                profile(device, &name, |g| model.decode(g, &step, &scratch).unwrap());
            }
            if mode == RowMode::Shared {
                let passes = draft.scratch(device, MAX_PROMPT_ROWS).unwrap();
                let rows = &scratch.captures().unwrap().rows;
                profile(device, &format!("draft after {start}"), |g| {
                    let (mut context, at) = (draft.context(device).unwrap(), start as u32);
                    let context = &mut context;
                    draft
                        .follow(g, device, context, rows, at, &ids[start..][..KEPT], &passes)
                        .unwrap();
                    draft
                        .propose(g, device, &model, context, ids[start], &passes)
                        .unwrap();
                });
            }
        }
    }
}
