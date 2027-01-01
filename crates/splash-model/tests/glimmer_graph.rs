//! Each layer of Muse Glimmer, on the stream that the GPU gives it, and the
//! logits against the CPU reference, which takes its projections from the GPU:
//! `glimmer_weights` checks those.
//!
//! Run: `SPLASH_RUST_GLIMMER_GGUF=<path> cargo test -p splash-model --release --test glimmer_graph -- --ignored --nocapture --test-threads=1`,
//! with the ids of `scripts/oracle/dump_long.py --family glimmer` in
//! `testdata/oracle/glimmer/long`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::iter::once;

use common::glimmer::{Glimmer, HIDDEN, paired};
use common::rows::run;
use common::{ids_of, project, relative_error, stored};
use splash_gguf::TensorType;
use splash_model::float::bf16_round;
use splash_model::glimmer::dimensions::GLIMMER_30B;
use splash_model::glimmer::graph::{Model, Scratch, Step};
use splash_model::glimmer::kv::LayerKind;
use splash_model::ops::Tree;
use splash_model::planes::Planes;
use splash_model::reference::{self, AttentionHistory, GlimmerAttention, softcap};
use splash_model::selection::RowMode;
use splash_model::target::{TargetModel, TargetScratch, TargetStates};

/// Of the norms that read the stream, and of those that end a sublayer.
const NORM_EPSILON: f64 = 1e-5;
const POST_NORM_EPSILON: f64 = 1e-8;
/// Error of what is not rounded to bf16, relative to its norm: embedded tokens
/// and logits (6e-8 when measured).
const EXACT: f32 = 1e-6;
/// Error of the stream after one layer (3.8e-3 at most when measured): the
/// probabilities of the attention round to bf16.
const LAYER_ERROR: f32 = 5e-3;

/// The reference of the first layers of a model, for the tokens of one lane.
struct Chain<'a> {
    glimmer: &'a Glimmer,
    model: &'a Model<'a>,
    attention: Vec<(GlimmerAttention, AttentionHistory)>,
}

impl<'a> Chain<'a> {
    fn new(glimmer: &'a Glimmer, model: &'a Model, layers: usize) -> Self {
        let head_norm = |layer: usize, name: &str| {
            let name = format!("blk.{layer}.{name}.weight");
            stored(glimmer.gguf(), &name, 1, (0..128).map(paired))
        };
        let attention = |layer| {
            let attention = GlimmerAttention {
                kind: match layer % 4 {
                    3 => LayerKind::Full,
                    _ => LayerKind::Sliding,
                },
                query_norm: head_norm(layer, "attn_q_norm"),
                key_norm: head_norm(layer, "attn_k_norm"),
                inverse_frequencies: GLIMMER_30B.inverse_frequencies(),
            };
            (attention, AttentionHistory::default())
        };
        Self {
            glimmer,
            model,
            attention: (0..layers).map(attention).collect(),
        }
    }

    fn row(&self, name: &str, row: usize) -> Vec<f32> {
        stored(self.glimmer.gguf(), name, HIDDEN, once(row))
    }

    fn norm(&self, layer: usize, name: &str) -> Vec<f32> {
        self.row(&format!("blk.{layer}.{name}.weight"), 0)
    }

    fn project(
        &self,
        segments: &[&Planes],
        input: &[f32],
        gates: Option<&[f32]>,
        dtype: TensorType,
    ) -> Vec<f32> {
        let columns = segments.iter().map(|s| s.rows).sum();
        let (device, mode) = (&self.glimmer.device, RowMode::Independent);
        project(device, mode, segments, input, gates, 1, dtype, columns)
    }

    /// The stream of a token as the first layer reads it.
    fn embed(&self, token: u32) -> Vec<f32> {
        let row = self.row("token_embd.weight", token as usize);
        reference::rms_norm(&row, &[1.0; HIDDEN], NORM_EPSILON)
    }

    /// The stream of the lane's next token after a layer, by the one before it.
    fn layer(&mut self, layer: usize, mut stream: Vec<f32>) -> Vec<f32> {
        let weights = &self.model.layers[layer];
        let bf16 = TensorType::BF16;
        let input = rounded_norm(&stream, &self.norm(layer, "attn_norm"));
        let mixer = &weights.attention;
        let packed = self.project(
            &[&mixer.query_gate, &mixer.key, &mixer.value],
            &input,
            None,
            bf16,
        );
        let (attention, history) = &mut self.attention[layer];
        attention.push(history, &packed);
        let hidden = attention.read(history, &packed, history.keys.len() - 1);
        let output = self.project(&[&mixer.output], &hidden, None, bf16);
        add_normed(
            &mut stream,
            &output,
            &self.norm(layer, "post_attention_norm"),
        );

        let input = rounded_norm(&stream, &self.norm(layer, "ffn_norm"));
        let gates = self.project(&[&weights.mlp.gate], &input, None, bf16);
        let up = self.project(&[&weights.mlp.up], &input, Some(&gates), bf16);
        let down = self.project(&[&weights.mlp.down], &up, None, bf16);
        add_normed(&mut stream, &down, &self.norm(layer, "post_ffw_norm"));
        stream
    }

    fn logits(&self, stream: &[f32]) -> Vec<f32> {
        let scaled = |w: f32| (f64::from(w) * GLIMMER_30B.logit_multiplier) as f32;
        let norm = self.row("output_norm.weight", 0);
        let norm: Vec<f32> = norm.into_iter().map(scaled).collect();
        let output = &self.model.head.output;
        let logits = self.project(
            &[output],
            &rounded_norm(stream, &norm),
            None,
            TensorType::F32,
        );
        let cap = GLIMMER_30B.logit_softcap;
        logits.into_iter().map(|l| softcap(l, cap)).collect()
    }
}

fn rounded_norm(stream: &[f32], weight: &[f32]) -> Vec<f32> {
    let normed = reference::rms_norm(stream, weight, NORM_EPSILON);
    normed.into_iter().map(bf16_round).collect()
}

fn add_normed(stream: &mut [f32], sublayer: &[f32], post: &[f32]) {
    let normed = reference::rms_norm(sublayer, post, POST_NORM_EPSILON);
    for (x, y) in stream.iter_mut().zip(normed) {
        *x += y;
    }
}

/// The stream that enters the first layer of a step, and what each of the
/// first `layers` leaves.
fn streams_of(
    glimmer: &Glimmer,
    model: &Model,
    step: &Step,
    scratch: &Scratch,
    layers: usize,
) -> Vec<Vec<f32>> {
    let device = &glimmer.device;
    let read = || {
        let mut stream: Vec<f32> = scratch.stream().read().unwrap();
        stream.truncate(step.block.rows() as usize * HIDDEN);
        stream
    };
    run(device, |g| model.embed(g, step, scratch).unwrap());
    let mut streams = vec![read()];
    for layer in 0..layers {
        run(device, |g| {
            model.decode_layer(g, layer, step, scratch).unwrap()
        });
        streams.push(read());
    }
    streams
}

/// Each layer against the reference's of the same stream, by the lane and the
/// token of each row.
fn check_streams(
    glimmer: &Glimmer,
    model: &Model,
    case: &str,
    rows: &[(usize, u32)],
    streams: &[Vec<f32>],
) {
    let lanes = rows.iter().map(|&(lane, _)| lane + 1).max().unwrap();
    let chain = |_| Chain::new(glimmer, model, streams.len() - 1);
    let mut chains: Vec<Chain> = (0..lanes).map(chain).collect();
    let embedded: Vec<f32> = rows.iter().flat_map(|&(_, t)| chains[0].embed(t)).collect();
    let error = relative_error(&streams[0], &embedded, HIDDEN);
    assert!(error <= EXACT, "{case}: embedded tokens {error}");
    for (layer, ends) in streams.windows(2).enumerate() {
        let before = ends[0].as_chunks::<HIDDEN>().0;
        let want: Vec<f32> = rows
            .iter()
            .zip(before)
            .flat_map(|(&(lane, _), row)| chains[lane].layer(layer, row.to_vec()))
            .collect();
        let error = relative_error(&ends[1], &want, HIDDEN);
        println!("{case}, layer {layer}: stream {error:e}");
        assert!(error <= LAYER_ERROR, "{case}, layer {layer}: {error}");
    }
}

/// The chunks of a prompt one after another through the first `layers`.
fn check_prompt(glimmer: &Glimmer, model: &Model, chunks: &[&[u32]], layers: usize) {
    let device = &glimmer.device;
    let tokens = chunks.concat();
    let count = tokens.len() as u32;
    let scratch = model.scratch(device, 1, count, count).unwrap();
    let mut states = model.states(device, 1, count).unwrap();
    let mut streams = vec![Vec::new(); layers + 1];
    for chunk in chunks {
        let step = model.prompt(device, &mut states, 0, chunk, &[]).unwrap();
        let of_chunk = streams_of(glimmer, model, &step, &scratch, layers);
        for (stream, rows) in streams.iter_mut().zip(of_chunk) {
            stream.extend(rows);
        }
        states.keep_prompt(&step);
    }
    let rows: Vec<_> = tokens.iter().map(|&token| (0, token)).collect();
    let case = format!("a prompt of {count} rows");
    check_streams(glimmer, model, &case, &rows, &streams);
}

/// Steps the tokens of each lane at once through the first `layers`, and
/// through the head after the last layer.
fn check(glimmer: &Glimmer, model: &Model, lanes: &[&[u32]], layers: usize) {
    let device = &glimmer.device;
    let rows: Vec<(usize, u32)> = (0..)
        .zip(lanes)
        .flat_map(|(lane, tokens)| tokens.iter().map(move |&token| (lane, token)))
        .collect();
    let count = rows.len() as u32;
    let scratch = model.scratch(device, lanes.len(), count, count).unwrap();
    let mut states = model.states(device, lanes.len(), count).unwrap();
    let ids: Vec<usize> = (0..lanes.len()).collect();
    let chain = |tokens: &&[u32]| Tree::chain(tokens.len() as u32).unwrap();
    let trees: Vec<Tree> = lanes.iter().map(chain).collect();
    let step = model.step_trees(device, &mut states, &ids, lanes, &trees);
    let step = step.unwrap();
    let case = format!("{:?}, {} lanes, {count} rows", model.mode, lanes.len());
    let streams = streams_of(glimmer, model, &step, &scratch, layers);
    check_streams(glimmer, model, &case, &rows, &streams);
    if layers < model.layers.len() {
        return;
    }
    run(device, |g| model.decode_head(g, &step, &scratch).unwrap());
    let got: Vec<f32> = scratch.logits().read().unwrap();
    let chain = Chain::new(glimmer, model, 0);
    for (row, stream) in streams[layers].as_chunks::<HIDDEN>().0.iter().enumerate() {
        let want = chain.logits(stream);
        let error = relative_error(&got[row * want.len()..][..want.len()], &want, want.len());
        println!("row {row}: logits {error:e}");
        assert!(error <= EXACT, "row {row}: logits {error}");
    }
}

#[test]
#[ignore = "needs Glimmer's GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn layers_and_logits_match_the_reference() {
    let glimmer = Glimmer::open();
    let mut model = Model::load(&glimmer.device, &glimmer.file).unwrap();
    let ids = ids_of("glimmer/long", 1000 + 5);
    let (text, other) = (&ids[..8], &ids[1000..]);
    // Three layers with a window, and one without.
    for mode in [RowMode::Shared, RowMode::Independent] {
        model.mode = mode;
        check(&glimmer, &model, &[text], 4);
        // Other tiles, and kernels without tables.
        check(&glimmer, &model, &[&text[..1]], 4);
        check(&glimmer, &model, &[&text[..3], other], 4);
    }
    // The second chunk reads the first's keys and values.
    check_prompt(&glimmer, &model, &[&text[..6], &text[6..]], 4);
    check_prompt(&glimmer, &model, &[&ids[..70], &ids[70..100]], 4);
    check(&glimmer, &model, &[text], model.layers.len());
}
