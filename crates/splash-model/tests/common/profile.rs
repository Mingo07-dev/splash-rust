//! Where the GPU's time of a drafted cycle goes, kernel by kernel.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use splash_metal::{CommandGraph, Device, Grid, Size3};
use splash_model::draft::Draft;
use splash_model::ops::{MAX_PROMPT_ROWS, Tree};
use splash_model::target::{TargetModel, TargetScratch, TargetStates};

use super::rows::run;

/// Rows of a step that a cycle keeps on average.
const KEPT: usize = 4;
/// Runs of a graph, whose least times count: the first also brings its buffers in.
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
    let reports: Vec<_> = (0..RUNS).map(|_| device.run(&graph).unwrap()).collect();
    let gpu = reports.iter().map(|r| r.gpu_time).min().unwrap();
    let waited = reports.iter().map(|r| r.wall_time).min().unwrap();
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
        milliseconds(gpu),
        milliseconds(waited),
        milliseconds(built),
        milliseconds(times.iter().sum()),
    );
    let mut kernels: Vec<_> = kernels.into_iter().collect();
    kernels.sort_by_key(|(_, (_, time))| std::cmp::Reverse(*time));
    for (kernel, (count, time)) in kernels.into_iter().take(LISTED) {
        println!("  {:6.2} ms {count:5} {kernel}", milliseconds(time));
    }
}

/// Profiles the parts of a cycle after the first `start` tokens of `ids`: the
/// verify step of each of `rows` sizes, and with a `draft` its passes.
pub fn profile_cycle<M: TargetModel>(
    device: &Device,
    model: &M,
    layers: &[u32],
    draft: Option<&Draft>,
    (ids, start): (&[u32], usize),
    rows: &[usize],
) {
    let tokens = ids.len() as u32;
    let scratch = model.scratch(device, 1, MAX_PROMPT_ROWS, tokens).unwrap();
    let scratch = model.capturing(device, scratch, layers, MAX_PROMPT_ROWS);
    let scratch = scratch.unwrap();
    let mut states = model.states(device, 1, tokens).unwrap();
    for chunk in ids[..start].chunks(MAX_PROMPT_ROWS as usize) {
        let step = model.prompt(device, &mut states, 0, chunk, &[]).unwrap();
        run(device, |g| model.decode(g, &step, &scratch).unwrap());
        states.keep_prompt(&step);
    }
    let mode = model.mode();
    for &rows in rows {
        let trees = [Tree::chain(rows as u32).unwrap()];
        let next = [&ids[start..][..rows]];
        let step = model.step_trees(device, &mut states, &[0], &next, &trees);
        let step = step.unwrap();
        let name = format!("verify of {rows} rows after {start}, {mode:?}");
        profile(device, &name, |g| model.decode(g, &step, &scratch).unwrap());
    }
    let Some(draft) = draft else { return };
    let passes = draft.scratch(device, MAX_PROMPT_ROWS).unwrap();
    let captured = scratch.captured().unwrap();
    profile(device, &format!("draft after {start}"), |g| {
        let (mut context, at) = (draft.context(device).unwrap(), start as u32);
        let context = &mut context;
        let kept = &ids[start..][..KEPT];
        draft
            .follow(g, device, context, captured, at, kept, &passes)
            .unwrap();
        draft
            .propose(g, device, model, context, ids[start], &passes)
            .unwrap();
    });
}
