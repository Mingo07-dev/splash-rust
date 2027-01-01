//! The whole model on M6's weights against a CPU chain of the reference's
//! layers, which takes its projections from the GPU: `m6_ops` checks those.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-model --release
//! --test m6_graph -- --ignored`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::*;
use splash_gguf::TensorType;
use splash_model::float::bf16_round;
use splash_model::planes::Planes;
use splash_model::qwen4::dimensions::QWEN4_35B;
use splash_model::qwen4::graph::{Model, Scratch, States, Step};
use splash_model::qwen4::ple::PleTable;
use splash_model::qwen4::weights::{HyperWeights, MixerWeights};
use splash_model::reference::{self, Attention, AttentionHistory, Gdn, GdnState, Ple};

const STREAMS: usize = 4;
const WIDTH: usize = STREAMS * HIDDEN;
const RANK: usize = 256;
/// Error of a stream or of a row's logits, relative to its norm. The chain
/// rounds in other places, so an expert's or a head's branch may differ by a
/// few 1e-3, and no layer takes that back.
const ERROR: f32 = 1e-2;

/// A mixer and what it carries from row to row.
enum Mixer {
    Gdn(Gdn<'static>, GdnState),
    Attention(Attention<'static>, AttentionHistory),
}

/// The reference of the first layers of a model, for one lane.
struct Chain<'a> {
    m6: &'a M6,
    model: &'a Model<'a>,
    mixers: Vec<Mixer>,
    ple: Ple<'static>,
    ple_history: Vec<Vec<f32>>,
    /// The table rows of each token's heads.
    table_rows: Vec<Vec<u64>>,
}

fn rounded(values: Vec<f32>) -> Vec<f32> {
    values.into_iter().map(bf16_round).collect()
}

impl<'a> Chain<'a> {
    fn new(m6: &'a M6, model: &'a Model<'a>, layers: u32, tokens: &[u32]) -> Self {
        let mixer = |layer| {
            if QWEN4_35B.is_full_attention(layer) {
                Mixer::Attention(reference_attention(m6, layer), AttentionHistory::default())
            } else {
                Mixer::Gdn(reference_gdn(m6, layer), GdnState::new(&QWEN4_35B))
            }
        };
        let norm = |name: &str| m6.stored(&format!("blk.1.ple_{name}.weight"), WIDTH, 0..1);
        let hash = PleTable::open(&m6.file, &QWEN4_35B).unwrap().hash;
        let heads = hash.rows(&[], tokens);
        Self {
            m6,
            model,
            mixers: (0..layers).map(mixer).collect(),
            ple: Ple {
                dims: &QWEN4_35B,
                key_norm: norm("norm_key"),
                query_norm: norm("norm_query"),
                convolution_norm: norm("norm_conv"),
                convolution: m6.stored("blk.1.ple_conv1d.weight", 4, 0..WIDTH),
            },
            ple_history: Vec::new(),
            table_rows: heads
                .chunks_exact(heads.len() / tokens.len())
                .map(<[_]>::to_vec)
                .collect(),
        }
    }

    fn project(&self, segments: &[&Planes], input: &[f32]) -> Vec<f32> {
        self.m6.project(segments, input, 1, TensorType::BF16)
    }

    fn embed(&self, token: u32) -> Vec<f32> {
        let row = token as usize..token as usize + 1;
        rounded(self.m6.stored("token_embd.weight", HIDDEN, row)).repeat(STREAMS)
    }

    /// The mix of a row's streams, and the weights of the branch it feeds.
    fn mix(&self, stem: &str, weights: &HyperWeights, streams: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let stored = |part: &str, rows| {
            let name = format!("{stem}_{part}.weight");
            self.m6.stored(&name, WIDTH, rows)
        };
        let normalized = reference::hyper_normalize(streams, &stored("norm", 0..1), STREAMS);
        let injected = if weights.inject.is_some() {
            let inject = stored("down_inject", RANK..RANK + STREAMS);
            reference::hyper_weights(&normalized, &inject, STREAMS)
        } else {
            Vec::new()
        };
        let normalized = rounded(normalized);
        let down = self.project(&[&weights.down], &normalized);
        let low = down.iter().map(|&x| reference::hyper_low(x, STREAMS));
        let gate = self.project(&[&weights.up], &rounded(low.collect()));
        let mixed = reference::hyper_mix(&normalized, &gate, STREAMS);
        (rounded(mixed), injected)
    }

    fn embed_ngrams(&mut self, token: usize, streams: &[f32]) -> Vec<f32> {
        let weights = self.model.layers[1].ple.as_ref().unwrap();
        let rows = self.table_rows[token].iter().map(|&r| r as usize);
        let name = "per_layer_token_embd.weight";
        let head = QWEN4_35B.ple_head as usize;
        let gathered = rounded(self.m6.stored(name, head, rows));
        let key = self.project(&[&weights.key], &gathered);
        let value = self.project(&[&weights.value], &gathered);
        self.ple.step(&mut self.ple_history, &key, &value, streams)
    }

    fn mix_tokens(&mut self, layer: usize, input: &[f32]) -> Vec<f32> {
        let weights = &self.model.layers[layer].mixer;
        let segments = match weights {
            MixerWeights::Gdn(w) => [&w.qkv, &w.gate, &w.beta_alpha],
            MixerWeights::Attention(w) => [&w.query_gate, &w.key, &w.value],
        };
        let packed = self.project(&segments, input);
        let hidden = match &mut self.mixers[layer] {
            Mixer::Gdn(gdn, state) => gdn.step(state, &packed),
            Mixer::Attention(attention, history) => attention.step(history, &packed),
        };
        let output = match weights {
            MixerWeights::Gdn(w) => &w.output,
            MixerWeights::Attention(w) => &w.output,
        };
        self.project(&[output], &hidden)
    }

    fn mix_experts(&self, layer: u32, input: &[f32]) -> Vec<f32> {
        let router = |name: &str, rows| {
            let weights = self
                .m6
                .stored(&format!("blk.{layer}.{name}.weight"), HIDDEN, 0..rows);
            let sums = reference::project(input, &weights, HIDDEN).into_iter();
            sums.map(|(sum, _)| sum).collect::<Vec<_>>()
        };
        let scores = router("ffn_gate_inp", QWEN4_35B.experts as usize);
        let shared = router("ffn_gate_inp_shexp", 1)[0];
        let mut sum = vec![0.0; HIDDEN];
        for (id, weight) in reference::moe_routes(&scores, shared, 8) {
            let expert = reference_expert(self.m6, layer, layer, id as usize);
            for (sum, x) in sum.iter_mut().zip(expert.output(input)) {
                *sum += weight * x;
            }
        }
        rounded(sum)
    }

    /// The streams of the row of `token`, the next one, after a layer.
    fn layer(&mut self, layer: usize, token: usize, mut streams: Vec<f32>) -> Vec<f32> {
        let weights = &self.model.layers[layer];
        if weights.ple.is_some() {
            streams = self.embed_ngrams(token, &streams);
        }
        let stem = |part: &str| format!("blk.{layer}.hc_{part}");
        let (input, injected) = self.mix(&stem("attn"), &weights.mixer_hyper, &streams);
        let branch = self.mix_tokens(layer, &input);
        streams = reference::hyper_combine(&streams, &branch, &injected);
        let (input, injected) = self.mix(&stem("ffn"), &weights.moe_hyper, &streams);
        let branch = self.mix_experts(layer as u32, &input);
        reference::hyper_combine(&streams, &branch, &injected)
    }

    fn logits(&self, streams: &[f32]) -> Vec<f32> {
        let head = &self.model.head;
        let (mixed, _) = self.mix("output_hc", &head.hyper, streams);
        self.m6.project(&[&head.output], &mixed, 1, TensorType::F32)
    }
}

/// The streams a layer of the GPU's left, with a branch still to be added.
fn streams_after(model: &Model, layer: usize, scratch: &Scratch, rows: usize) -> Vec<f32> {
    let residual = &scratch.residual;
    let mut streams: Vec<f32> = residual.streams.read().unwrap();
    streams.truncate(rows * WIDTH);
    if !model.defers_combine(layer) {
        return streams;
    }
    let branch = read_bf16(&residual.branch);
    let weights: Vec<f32> = residual.weights.read().unwrap();
    let rows = streams.as_chunks::<WIDTH>().0.iter();
    rows.zip(branch.as_chunks::<HIDDEN>().0)
        .zip(weights.as_chunks::<STREAMS>().0)
        .flat_map(|((x, b), w)| reference::hyper_combine(x, b, w))
        .collect()
}

/// Runs the first layers of a step: the streams each leaves.
fn streams_of(
    m6: &M6,
    model: &Model,
    step: &Step,
    scratch: &Scratch,
    layers: usize,
) -> Vec<Vec<f32>> {
    m6.run(|g| model.embed(g, step, scratch));
    let run = |layer| {
        m6.run(|g| model.decode_layer(g, layer, step, scratch).unwrap());
        streams_after(model, layer, scratch, step.block.rows() as usize)
    };
    (0..layers).map(run).collect()
}

/// The chunks of a prompt one after another through the first `layers`,
/// against a chain on its own streams.
fn check_prompt(m6: &M6, model: &Model, chunks: &[&[u32]], layers: usize) {
    let device = &m6.device;
    let tokens = chunks.concat();
    let rows = tokens.len() as u32;
    let scratch = model.scratch(device, 1, rows, rows).unwrap();
    let mut states = States::new(device, &model.dims, 1, rows).unwrap();
    let mut got = vec![Vec::new(); layers];
    for chunk in chunks {
        let step = model.prompt(device, &mut states, 0, chunk, &[]).unwrap();
        let streams = streams_of(m6, model, &step, &scratch, layers);
        for (got, streams) in got.iter_mut().zip(streams) {
            got.extend(streams);
        }
        states.keep_prompt(&step);
    }
    let mut chain = Chain::new(m6, model, layers as u32, &tokens);
    let mut want: Vec<Vec<f32>> = tokens.iter().map(|&t| chain.embed(t)).collect();
    for (layer, got) in got.iter().enumerate() {
        for (token, row) in want.iter_mut().enumerate() {
            *row = chain.layer(layer, token, std::mem::take(row));
        }
        let error = relative_error(got, &want.concat(), HIDDEN);
        println!("a prompt of {rows} rows, layer {layer}: streams {error:e}");
        assert!(error <= ERROR, "prompt, layer {layer}: {error}");
    }
}

/// Steps the tokens of each lane at once through the first `layers`, the GPU
/// and a chain a lane each on their own streams, and through the head after
/// the last layer.
fn check(m6: &M6, model: &Model, lanes: &[&[u32]], layers: usize) {
    let device = &m6.device;
    let rows: usize = lanes.iter().map(|tokens| tokens.len()).sum();
    let ids: Vec<usize> = (0..lanes.len()).collect();
    let (count, rows) = (lanes.len(), rows as u32);
    let scratch = model.scratch(device, count, rows, rows).unwrap();
    let mut states = States::new(device, &model.dims, count, rows).unwrap();
    let step = model.step(device, &mut states, &ids, lanes).unwrap();
    let mut chains: Vec<Chain> = lanes
        .iter()
        .map(|tokens| Chain::new(m6, model, layers as u32, tokens))
        .collect();
    let places: Vec<(usize, usize)> = ids
        .iter()
        .flat_map(|&lane| (0..lanes[lane].len()).map(move |token| (lane, token)))
        .collect();
    let mut want: Vec<Vec<f32>> = places
        .iter()
        .map(|&(lane, token)| chains[lane].embed(lanes[lane][token]))
        .collect();
    let case = format!("{} lanes, {rows} rows", lanes.len());
    let streams = streams_of(m6, model, &step, &scratch, layers);
    for (layer, got) in streams.iter().enumerate() {
        for (&(lane, token), row) in places.iter().zip(&mut want) {
            *row = chains[lane].layer(layer, token, std::mem::take(row));
        }
        let error = relative_error(got, &want.concat(), HIDDEN);
        println!("{case}, layer {layer}: streams {error:e}");
        assert!(error <= ERROR, "{case}, layer {layer}: {error}");
    }
    if layers == model.layers.len() {
        m6.run(|g| model.decode_head(g, &step, &scratch).unwrap());
        let got: Vec<f32> = scratch.logits.read().unwrap();
        for (row, streams) in want.iter().enumerate() {
            let want = chains[places[row].0].logits(streams);
            let got = &got[row * want.len()..][..want.len()];
            let error = relative_error(got, &want, want.len());
            println!("row {row}: logits {error:e}");
            assert!(error <= ERROR, "row {row}: logits {error}");
            assert_eq!(reference::argmax(got), reference::argmax(&want));
        }
    }
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn layers_and_logits_match_the_reference_chain() {
    let m6 = M6::open();
    let model = Model::load(&m6.device, &m6.file).unwrap();
    // More rows than the n-gram convolution's reach of nine.
    let text = [29664, 22413, 6436, 11, 271, 40, 1044, 4237, 310, 3668, 364];
    check(&m6, &model, &[&text], 4);
    // The second chunk reads the first's n-grams, state and keys.
    check_prompt(&m6, &model, &[&text[..6], &text[6..]], 4);
    // A lane's rows do not depend on its neighbour's.
    let other = [40, 1044, 4237, 29664, 22413];
    check(&m6, &model, &[&text, &other], 4);
    check(&m6, &model, &[&text[..1]], model.layers.len());
}
