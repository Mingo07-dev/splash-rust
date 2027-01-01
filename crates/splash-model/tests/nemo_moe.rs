//! NemoChonk's residual streams and experts, against the CPU formulas.
//!
//! Run: `SPLASH_RUST_NEMO_GGUF=<path> cargo test -p splash-model --release --test nemo_moe -- --ignored --nocapture`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::collections::BTreeSet;

use common::nemo::{HIDDEN, Nemo, rows_of};
use common::{relative_error, sample, stored};
use splash_metal::Buffer;
use splash_model::nemochonk::dimensions::NEMO_95B;
use splash_model::nemochonk::weights::{FeedForwardWeights, MoeWeights};
use splash_model::ops::{
    LatentMoe, LatentMoeScratch, WideRead, WideRows, WideWrite, clamped_square,
};
use splash_model::reference::{self, UngatedExpert, biased_routes, project};

const EXPERTS: usize = 512;
const TOP: usize = 10;
const LATENT: usize = 768;
const EXPERT_WIDTH: usize = 4096;
/// A layer of experts, and the one after it.
const LAYER: u32 = 8;
/// Error of a row, relative to its norm: its last rounding to bf16, and that
/// of an expert's squares before it.
const ROW_ERROR: f32 = 1.01 / 256.0;
const EXPERT_ERROR: f32 = 2.02 / 256.0;

fn experts_of(nemo: &Nemo, layer: u32) -> Box<MoeWeights> {
    match nemo.layer(layer).feed_forward.expect("a network").weights {
        FeedForwardWeights::Experts(weights) => weights,
        FeedForwardWeights::Dense(_) => panic!("layer {layer} has no experts"),
    }
}

struct Outcome {
    selected: Vec<u32>,
    weights: Vec<f32>,
    /// Each route's expert output.
    experts: Vec<Vec<f32>>,
    output: Vec<f32>,
}

/// The routed experts over hidden rows that route and latent ones they read.
fn run(
    nemo: &Nemo,
    weights: &MoeWeights,
    rows: usize,
    [hidden, latent]: [&[f32]; 2],
    scratch: &LatentMoeScratch,
) -> Outcome {
    let (hidden, latent) = (nemo.bf16(hidden), nemo.bf16(latent));
    let output = nemo.room(rows * LATENT);
    let moe = LatentMoe {
        dims: &NEMO_95B,
        weights,
        rows: rows as u32,
        scratch,
    };
    nemo.run(|g| {
        moe.route(g, &hidden).unwrap();
        moe.experts(g, &latent);
        moe.combine(g, &output);
    });
    let routes = rows * TOP;
    let grouped = rows_of(&scratch.expert_output, routes, LATENT);
    let places = &scratch.route_rows.read::<u32>().unwrap()[..routes];
    let mut distinct = places.to_vec();
    distinct.sort_unstable();
    assert!(distinct.iter().copied().eq(0..routes as u32), "the places");
    let place = |&row: &u32| grouped[row as usize * LATENT..][..LATENT].to_vec();
    Outcome {
        selected: scratch.selected.read::<u32>().unwrap()[..routes].to_vec(),
        weights: scratch.weights.read::<f32>().unwrap()[..routes].to_vec(),
        experts: places.iter().map(place).collect(),
        output: rows_of(&output, rows, LATENT),
    }
}

fn check_routes(nemo: &Nemo, layer: u32, hidden: &[f32], outcome: &Outcome) {
    let router = nemo.tensor(layer, "ffn_gate_inp.weight", HIDDEN);
    let bias = nemo.tensor(layer, "exp_probs_b.bias", EXPERTS);
    let scores = project(hidden, &router, HIDDEN);
    for (row, scores) in scores.chunks(EXPERTS).enumerate() {
        let scores: Vec<f32> = scores.iter().map(|s| s.0).collect();
        let want = biased_routes(&scores, &bias, TOP, NEMO_95B.routed_scale);
        for (rank, (expert, weight)) in want.into_iter().enumerate() {
            let route = row * TOP + rank;
            assert_eq!(outcome.selected[route], expert, "row {row}, rank {rank}");
            let error = (outcome.weights[route] - weight).abs() / weight;
            assert!(error < 1e-4, "row {row}, rank {rank}: {error}");
        }
    }
}

fn check_experts(nemo: &Nemo, layer: u32, latent: &[f32], outcome: &Outcome) -> f32 {
    let part = |name: &str, columns: usize, rows: usize, expert: usize| {
        let name = format!("blk.{layer}.{name}.weight");
        stored(
            &nemo.file,
            &name,
            columns,
            expert * rows..(expert + 1) * rows,
        )
    };
    let mut routes: Vec<usize> = (0..outcome.selected.len()).collect();
    routes.sort_by_key(|&r| outcome.selected[r]);
    let mut worst = 0f32;
    for routes in routes.chunk_by(|&a, &b| outcome.selected[a] == outcome.selected[b]) {
        let id = outcome.selected[routes[0]] as usize;
        let expert = UngatedExpert {
            up: part("ffn_up_exps", LATENT, EXPERT_WIDTH, id),
            down: part("ffn_down_exps", EXPERT_WIDTH, LATENT, id),
        };
        for &route in routes {
            let want = expert.output(&latent[route / TOP * LATENT..][..LATENT]);
            worst = worst.max(relative_error(&outcome.experts[route], &want, LATENT));
        }
    }
    worst
}

fn check_sums(nemo: &Nemo, layer: u32, outcome: &Outcome) -> f32 {
    let norm = nemo.tensor(layer, "ffn_routed_norm.weight", LATENT);
    let rows = outcome.experts.chunks(TOP).zip(outcome.weights.chunks(TOP));
    let want: Vec<f32> = rows
        .flat_map(|(experts, weights)| {
            let mut sum = vec![0f32; LATENT];
            for (expert, weight) in experts.iter().zip(weights) {
                sum.iter_mut()
                    .zip(expert)
                    .for_each(|(s, x)| *s += weight * x);
            }
            reference::rms_norm(&sum, &norm, NEMO_95B.norm_epsilon.into())
        })
        .collect();
    relative_error(&outcome.output, &want, LATENT)
}

/// Layers of experts whose types no layer before them has.
fn layers_of_every_type(nemo: &Nemo) -> Vec<u32> {
    let mut seen = BTreeSet::new();
    let types = |layer: u32| {
        let names = ["up", "down"].map(|part| format!("blk.{layer}.ffn_{part}_exps.weight"));
        let types = names.map(|name| nemo.file.tensor(&name).map(|tensor| tensor.dtype.name()));
        types[0].is_some().then_some(types)
    };
    (0..NEMO_95B.layers)
        .filter(|&layer| types(layer).is_some_and(|types| seen.insert(types)))
        .collect()
}

#[test]
#[ignore = "needs the NemoChonk GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn every_row_count_takes_its_experts() {
    let nemo = Nemo::open();
    // Tiles of 8 rows up to 51 rows, of 32 after.
    let steps = [1, 3, 8, 51, 100];
    let scratch = LatentMoeScratch::new(&nemo.device, &NEMO_95B, 100).unwrap();
    let hidden = sample(100, HIDDEN, 1.0);
    let latent = sample(100, LATENT, 1.0);
    for layer in layers_of_every_type(&nemo) {
        let weights = experts_of(&nemo, layer);
        let formats = [&weights.experts.up, &weights.experts.down].map(|part| part.format.name);
        for rows in steps {
            let inputs = [&hidden[..rows * HIDDEN], &latent[..rows * LATENT]];
            let outcome = run(&nemo, &weights, rows, inputs, &scratch);
            check_routes(&nemo, layer, inputs[0], &outcome);
            let experts = check_experts(&nemo, layer, inputs[1], &outcome);
            let sums = check_sums(&nemo, layer, &outcome);
            println!("layer {layer} {formats:?}, {rows} rows: experts {experts:e}, sums {sums:e}");
            assert!(experts <= EXPERT_ERROR && sums <= 2.0 * ROW_ERROR);
        }
    }
}

/// A row's experts take tiles of any height.
#[test]
#[ignore = "needs the NemoChonk GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn a_row_has_the_bits_it_has_alone() {
    let nemo = Nemo::open();
    let weights = experts_of(&nemo, LAYER);
    let scratch = LatentMoeScratch::new(&nemo.device, &NEMO_95B, 60).unwrap();
    let (hidden, latent) = (sample(1, HIDDEN, 1.0), sample(1, LATENT, 1.0));
    let alone = run(&nemo, &weights, 1, [&hidden, &latent], &scratch);
    for copies in [2, 3, 8, 13, 60] {
        let inputs = [hidden.repeat(copies), latent.repeat(copies)];
        let got = run(&nemo, &weights, copies, [&inputs[0], &inputs[1]], &scratch);
        assert!(got.output == alone.output.repeat(copies), "{copies} copies");
    }
}

/// The streams of `rows` rows after a start and two writes, and all that was
/// read of them.
#[test]
#[ignore = "needs the NemoChonk GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn the_streams_are_read_and_written_as_the_formulas_say() {
    const ROWS: usize = 3;
    let nemo = Nemo::open();
    let layer = nemo.layer(LAYER);
    let network = layer.feed_forward.as_ref().unwrap();
    let experts = experts_of(&nemo, LAYER);
    let rows_in = sample(4 * ROWS, HIDDEN, 1.0);
    let [embedded, mixed, routed, shared] =
        [0, 1, 2, 3].map(|i| &rows_in[i * ROWS * HIDDEN..][..ROWS * HIDDEN]);
    let streams = nemo
        .device
        .buffer_with(&vec![0f32; 3 * ROWS * HIDDEN])
        .unwrap();
    let outputs: Vec<Buffer> = (0..5).map(|_| nemo.room(ROWS * HIDDEN)).collect();
    let [embedded_at, mixed_at, routed_at, shared_at] =
        [embedded, mixed, routed, shared].map(|rows| nemo.bf16(rows));
    let wide = WideRows {
        dims: &NEMO_95B,
        streams: &streams,
        rows: ROWS as u32,
    };
    let reads = [
        &layer.read,
        &experts.read,
        &network.read,
        &layer.read,
        &network.read,
    ];
    let read = |i: usize| WideRead {
        weights: reads[i],
        output: &outputs[i],
    };
    nemo.run(|g| {
        wide.start(g, &embedded_at, read(0), Some(read(1)));
        let write = WideWrite {
            weights: &layer.write,
            update: &mixed_at,
            plus: None,
        };
        wide.write_read(g, write, read(2), None);
        let write = WideWrite {
            weights: &network.write,
            update: &routed_at,
            plus: Some(&shared_at),
        };
        wide.write_read(g, write, read(3), None);
        wide.write(g, &layer.write, &mixed_at);
        wide.read(g, read(4), None);
    });

    let values = |name: &str| nemo.tensor(LAYER, &format!("{name}.weight"), 1);
    let writes = ["hc_attn", "hc_ffn"]
        .map(|block| ["mix", "write"].map(|part| values(&format!("{block}_{part}"))));
    let weights_of = [
        ("hc_attn_read", "attn_norm"),
        ("hc_moe_read", "ffn_pre_exp_norm"),
        ("hc_ffn_read", "ffn_norm"),
        ("hc_attn_read", "attn_norm"),
        ("hc_ffn_read", "ffn_norm"),
    ]
    .map(|(streams, norm)| (values(streams), values(norm)));
    let mut want = vec![Vec::new(); 5];
    let mut ends = Vec::new();
    for row in 0..ROWS {
        let of = |rows: &[f32]| rows[row * HIDDEN..][..HIDDEN].to_vec();
        let mut at = of(embedded).repeat(3);
        let mut look = |i: usize, at: &[f32]| {
            let (streams, norm) = &weights_of[i];
            want[i].extend(reference::wide_read(
                at,
                streams,
                norm,
                NEMO_95B.norm_epsilon,
            ));
        };
        look(0, &at);
        look(1, &at);
        at = reference::wide_write(&at, &of(mixed), &writes[0][0], &writes[0][1]);
        look(2, &at);
        let sum = of(routed).into_iter().zip(of(shared));
        let sum: Vec<f32> = sum
            .map(|(a, b)| splash_model::float::bf16_round(a + b))
            .collect();
        at = reference::wide_write(&at, &sum, &writes[1][0], &writes[1][1]);
        look(3, &at);
        at = reference::wide_write(&at, &of(mixed), &writes[0][0], &writes[0][1]);
        look(4, &at);
        ends.extend(at);
    }
    let error = relative_error(&streams.read::<f32>().unwrap(), &ends, HIDDEN);
    println!("streams: {error:e}");
    assert!(error < 1e-5);
    for (i, (output, want)) in outputs.iter().zip(&want).enumerate() {
        let error = relative_error(&rows_of(output, ROWS, HIDDEN), want, HIDDEN);
        println!("read {i}: {error:e}");
        assert!(error < ROW_ERROR);
    }
}

#[test]
#[ignore = "needs the NemoChonk GGUF (SPLASH_RUST_NEMO_GGUF)"]
fn values_are_clamped_and_squared() {
    let nemo = Nemo::open();
    // Not a whole number of vectors.
    let values: Vec<f32> = (-1500..1503).map(|i| i as f32 / 32.0).collect();
    let buffer = nemo.bf16(&values);
    nemo.run(|g| clamped_square(g, &buffer, values.len() as u32));
    let got = rows_of(&buffer, 1, values.len());
    let input = values.iter().map(|&v| splash_model::float::bf16_round(v));
    for (x, got) in input.zip(got) {
        let want = reference::clamped_square(x);
        assert!((got - want).abs() <= want / 128.0, "{x}: {got} for {want}");
    }
}
