//! M6's mixture of experts against the CPU's, for each mix of formats its
//! layers have.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-model --release --test m6_moe -- --ignored`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::*;
use splash_model::ops::MoeScratch;
use splash_model::qwen4::dimensions::QWEN4_35B;
use splash_model::qwen4::layers::MoeLayer;
use splash_model::qwen4::weights::MoeWeights;
use splash_model::reference::{moe_routes, project};
use splash_model::selection::RowMode;

const EXPERTS: usize = 256;
const TOP: usize = 8;
const ROUTES: usize = TOP + 1;
/// Error of a route's weight, relative to it: that of its score, in a softmax.
const WEIGHT_ERROR: f32 = 1e-3;
/// Error of an expert's output, relative to its norm: fp32 sums a hair apart
/// round to neighbouring bf16 values, three times on the way.
const EXPERT_ERROR: f32 = 4e-3;

/// The layers whose tensors a MoE block takes.
#[derive(Clone, Copy, Debug)]
struct Source {
    layer: u32,
    /// The layer of the up projections.
    up: u32,
}

impl Source {
    fn of(layer: u32) -> Self {
        Self { layer, up: layer }
    }

    fn weights(self, m6: &M6) -> MoeWeights {
        let load = |layer| m6.loader().layer(layer).unwrap().moe;
        let mut weights = load(self.layer);
        if self.up != self.layer {
            let other = load(self.up);
            weights.experts.up = other.experts.up;
            weights.shared.up = other.shared.up;
        }
        weights
    }
}

/// What a step left, by row and route.
struct Outcome {
    selected: Vec<u32>,
    weights: Vec<f32>,
    route_rows: Vec<u32>,
    expert_output: Vec<f32>,
    output: Vec<f32>,
}

fn run(
    m6: &M6,
    weights: &MoeWeights,
    mode: RowMode,
    input: &[f32],
    scratch: &MoeScratch,
) -> Outcome {
    let rows = input.len() / HIDDEN;
    let input = m6.device.buffer_with(&to_bf16(input)).unwrap();
    let output = m6.bf16(rows * HIDDEN);
    let layer = MoeLayer {
        dims: &QWEN4_35B,
        weights,
        mode,
    };
    m6.run(|g| {
        layer
            .decode(g, rows as u32, &input, &output, scratch)
            .unwrap()
    });
    let routes = rows * ROUTES;
    let expert_output = scratch.expert_output.view(0, routes * HIDDEN * 2);
    Outcome {
        selected: scratch.selected.read().unwrap()[..routes].to_vec(),
        weights: scratch.weights.read().unwrap()[..routes].to_vec(),
        route_rows: scratch.route_rows.read().unwrap()[..routes].to_vec(),
        expert_output: read_bf16(&expert_output.unwrap()),
        output: read_bf16(&output),
    }
}

impl Outcome {
    /// The routes' expert outputs in the routes' order: threads race for the
    /// places within an expert's tiles.
    fn placed(&self) -> Vec<f32> {
        let places = self.route_rows.iter().map(|&place| place as usize * HIDDEN);
        places
            .flat_map(|at| &self.expert_output[at..at + HIDDEN])
            .copied()
            .collect()
    }
}

/// Whether two runs agree.
fn same(a: &Outcome, b: &Outcome) -> bool {
    a.selected == b.selected
        && a.weights == b.weights
        && a.output == b.output
        && a.placed() == b.placed()
}

/// Every row's routes: the experts exactly, their weights closely.
fn check_routes(m6: &M6, label: &str, layer: u32, input: &[f32], outcome: &Outcome) {
    let router = |name: &str, rows| {
        let weights = m6.stored(&format!("blk.{layer}.{name}.weight"), HIDDEN, 0..rows);
        let sums = project(input, &weights, HIDDEN).into_iter();
        sums.map(|(sum, _)| sum).collect::<Vec<_>>()
    };
    let scores = router("ffn_gate_inp", EXPERTS);
    let shared = router("ffn_gate_inp_shexp", 1);
    for (row, scores) in scores.as_chunks::<EXPERTS>().0.iter().enumerate() {
        let (ids, weights): (Vec<u32>, Vec<f32>) =
            moe_routes(scores, shared[row], TOP).into_iter().unzip();
        let routes = row * ROUTES..(row + 1) * ROUTES;
        assert_eq!(outcome.selected[routes.clone()], ids, "{label}, row {row}");
        let got = &outcome.weights[routes];
        assert_close(
            &format!("{label}, row {row}"),
            got,
            &weights,
            WEIGHT_ERROR,
            0.0,
        );
    }
}

/// Every route's expert output; the largest error, relative to the norm.
fn check_experts(m6: &M6, label: &str, source: Source, input: &[f32], outcome: &Outcome) -> f32 {
    let mut places = outcome.route_rows.clone();
    places.sort_unstable();
    places.dedup();
    assert_eq!(
        places.len(),
        outcome.route_rows.len(),
        "{label}: shared places"
    );
    let mut worst = 0f32;
    for id in 0..=EXPERTS {
        let selected = outcome.selected.iter().enumerate();
        let routes: Vec<usize> = selected
            .filter(|&(_, &e)| e as usize == id)
            .map(|(route, _)| route)
            .collect();
        if routes.is_empty() {
            continue;
        }
        let expert = reference_expert(m6, source.layer, source.up, id);
        for route in routes {
            let want = expert.output(&input[route / ROUTES * HIDDEN..][..HIDDEN]);
            let place = outcome.route_rows[route] as usize;
            let got = &outcome.expert_output[place * HIDDEN..][..HIDDEN];
            let error = relative_error(got, &want, HIDDEN);
            assert!(
                error <= EXPERT_ERROR,
                "{label}, route {route}, expert {id}: {error}"
            );
            worst = worst.max(error);
        }
    }
    worst
}

/// The rows' sums of the outputs the GPU's experts left.
fn check_sums(label: &str, outcome: &Outcome) {
    for (row, output) in outcome.output.as_chunks::<HIDDEN>().0.iter().enumerate() {
        let (mut want, mut magnitude) = (vec![0f32; HIDDEN], 0f32);
        for route in row * ROUTES..(row + 1) * ROUTES {
            let place = outcome.route_rows[route] as usize;
            let expert = &outcome.expert_output[place * HIDDEN..][..HIDDEN];
            for (sum, x) in want.iter_mut().zip(expert) {
                let term = outcome.weights[route] * x;
                *sum += term;
                magnitude = magnitude.max(term.abs());
            }
        }
        let label = format!("{label}, row {row}: sum");
        assert_close(&label, output, &want, BF16_ERROR, magnitude * 1e-5);
    }
}

/// Steps of the given row counts, over the same scratch.
fn check(source: Source, steps: &[usize]) {
    let m6 = M6::open();
    let weights = source.weights(&m6);
    let most = *steps.iter().max().unwrap();
    let scratch = MoeScratch::new(&m6.device, &QWEN4_35B, most as u32).unwrap();
    let inputs = sample(most, HIDDEN, 1.0);
    let modes = [RowMode::Shared, RowMode::Independent];
    for (rows, mode) in steps
        .iter()
        .flat_map(|&rows| modes.map(|mode| (rows, mode)))
    {
        let label = format!("{source:?}, {rows} rows, {mode:?}");
        let input = &inputs[..rows * HIDDEN];
        let outcome = run(&m6, &weights, mode, input, &scratch);
        let again = run(&m6, &weights, mode, input, &scratch);
        assert!(same(&outcome, &again), "{label}: a second run differs");
        check_routes(&m6, &label, source.layer, input, &outcome);
        let worst = check_experts(&m6, &label, source, input, &outcome);
        check_sums(&label, &outcome);
        let mut experts = outcome.selected;
        experts.sort_unstable();
        experts.dedup();
        println!("{label}: {} experts, error {worst:e}", experts.len());
    }
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn every_row_count_takes_its_experts() {
    // Tiles of 8 rows up to 32 rows, of 32 after; another combine from 64.
    check(Source::of(0), &[1, 2, 3, 8, 32, 33, 64, 5]);
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn a_float_shared_down_takes_the_rows() {
    check(Source::of(8), &[1, 3, 16, 40]);
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn split_columns_take_the_rows() {
    for layer in [24, 36] {
        check(Source::of(layer), &[1, 3, 16, 40]);
    }
}

/// M6 has no such layer.
#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn gate_and_up_may_differ_in_format() {
    check(Source { layer: 8, up: 24 }, &[1, 3, 40]);
}

/// Copies of one row fill their experts' tiles alike: the chain tile and the
/// MMA one, which takes over from three rows on, must give it the same bits.
#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn independent_rows_have_the_bits_of_a_row_alone() {
    let m6 = M6::open();
    let scratch = MoeScratch::new(&m6.device, &QWEN4_35B, 8).unwrap();
    let inputs = sample(4, HIDDEN, 1.0);
    let mixed = Source { layer: 8, up: 24 };
    for source in [0, 8, 24, 36].map(Source::of).into_iter().chain([mixed]) {
        let weights = source.weights(&m6);
        for (row, input) in inputs.as_chunks::<HIDDEN>().0.iter().enumerate() {
            let run = |copies: usize| {
                let input = input.repeat(copies);
                run(&m6, &weights, RowMode::Independent, &input, &scratch)
            };
            let alone = run(1);
            for copies in [2, 3, 8] {
                let got = run(copies);
                let label = format!("{source:?}, row {row}, {copies} copies");
                assert_eq!(got.output, alone.output.repeat(copies), "{label}");
                assert_eq!(got.placed(), alone.placed().repeat(copies), "{label}");
            }
        }
    }
}
