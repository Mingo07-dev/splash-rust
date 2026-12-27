//! The draft after M6's rows: what it takes in from the target and what it
//! proposes, against upstream's and against the CPU reference.
//!
//! Run: `SPLASH_RUST_DRAFT=<folder> SPLASH_RUST_M6_GGUF=<path> cargo test
//! -p splash-model --release --test m6_draft -- --ignored --nocapture`, with
//! what `scripts/oracle/dump_teacher_logits.py --draft` writes.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::path::{Path, PathBuf};

use common::*;
use serde_json::Value;
use splash_metal::Buffer;
use splash_model::affine::{dequantize_affine4, quantize_affine4};
use splash_model::draft::{Draft, DraftDimensions, DraftScratch};
use splash_model::float::bf16_to_f32;
use splash_model::ops::{CANDIDATES, DRAFT_ROWS, Lattice, MAX_PROMPT_ROWS};
use splash_model::qwen4::graph::{Model, States};
use splash_model::reference::{self, AttentionHistory};
use splash_model::safetensors::SafetensorsFile;
use splash_model::target::TargetModel;

/// The tokens before each of the oracle's proposals.
const STARTS: [usize; 3] = [100, 700, 2040];
/// The one the reference, slow, follows too.
const REFERENCE_START: usize = 100;

const WIDTH: usize = CANDIDATES as usize;

fn oracle(name: &str) -> PathBuf {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/oracle");
    Path::new(folder).join(name)
}

fn words<const N: usize, T>(name: &str, word: fn([u8; N]) -> T) -> Vec<T> {
    let bytes = std::fs::read(oracle(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let words = bytes.as_chunks().0.iter();
    words.map(|&bytes| word(bytes)).collect()
}

/// Upstream's proposal after `start` tokens, and its anchor.
fn upstream_lattice(start: usize) -> (Lattice, u32) {
    let text = std::fs::read(oracle(&format!("draft/start_{start}.json"))).unwrap();
    let json: Value = serde_json::from_slice(&text).unwrap();
    let numbers = |name: &str| -> Vec<f64> {
        let list = json[name].as_array().expect(name).iter();
        list.map(|n| n.as_f64().unwrap()).collect()
    };
    let floats = |name| numbers(name).iter().map(|&n| n as f32).collect();
    let lattice = Lattice {
        tokens: numbers("candidates").iter().map(|&n| n as u32).collect(),
        logits: floats("unary"),
        edges: floats("edges"),
    };
    (lattice, json["anchor"].as_u64().unwrap() as u32)
}

/// Prints how far a proposal is from upstream's, and holds it to `bound` on
/// the logits and edges of the candidates both have.
fn assert_agrees(label: &str, got: &Lattice, want: &Lattice, bound: f32) {
    let (mut shared, mut worst, mut worst_edge) = (0, 0.0f32, 0.0f32);
    for position in 0..want.tokens.len() / WIDTH {
        let row = position * WIDTH..(position + 1) * WIDTH;
        let (ours, theirs) = (&got.tokens[row.clone()], &want.tokens[row.clone()]);
        let places = theirs.iter().map(|t| ours.iter().position(|o| o == t));
        for (theirs, ours) in places.enumerate().filter_map(|(t, o)| Some((t, o?))) {
            shared += 1;
            let difference = got.logits[row.start + ours] - want.logits[row.start + theirs];
            worst = worst.max(difference.abs());
            // The first position's edges are the anchor's.
            if position == 0 {
                let table = position * WIDTH * WIDTH;
                let difference = got.edges[table + ours] - want.edges[table + theirs];
                worst_edge = worst_edge.max(difference.abs());
            }
        }
        assert_eq!(ours[0], theirs[0], "{label}: best of position {position}");
    }
    println!(
        "{label}: {shared} of {} candidates shared, logits off by at most {worst}, \
         the anchor's edges by {worst_edge}",
        want.tokens.len()
    );
    assert!(worst <= bound && worst_edge <= bound, "{label}");
    assert!(shared * 10 >= want.tokens.len() * 9, "{label}");
}

/// The draft's weights as its tiles hold them, for the reference.
fn reference_draft(folder: &Path, dims: &DraftDimensions) -> reference::Draft {
    let file = SafetensorsFile::open(folder.join("model.safetensors")).unwrap();
    let hidden = dims.hidden as usize;
    let floats = |name: &str, shape: &[usize]| -> Vec<f32> {
        let bytes = file.tensor(name, shape).unwrap().bytes;
        let words = bytes.as_chunks().0.iter();
        words.map(|&w| bf16_to_f32(u16::from_le_bytes(w))).collect()
    };
    let rounded = |stem: &str, rows: usize, columns: usize| -> Vec<f32> {
        let tensor = file.tensor(&format!("{stem}.weight"), &[rows, columns]);
        let rows = tensor.unwrap().bytes.chunks_exact(2 * columns);
        rows.flat_map(|row| dequantize_affine4(&quantize_affine4(row).unwrap()))
            .collect()
    };
    let head = dims.head as usize;
    let (width, kv_width) = (dims.heads as usize * head, dims.kv_heads as usize * head);
    let kernel_rows = 2 * dims.conv_taps as usize * hidden / dims.conv_group as usize;
    let mlp_width = dims.mlp_width as usize;
    let layer = |n: u32| {
        let name = |part: &str| format!("layers.{n}.{part}");
        let project = |part: &str, rows, columns| rounded(&name(part), rows, columns);
        let norm = |part: &str, columns| floats(&name(&format!("{part}.weight")), &[columns]);
        let conv = |part: &str| reference::DraftConv {
            base: floats(
                &name(&format!("{part}.base_kernel")),
                &[2, dims.conv_taps as usize, hidden],
            ),
            kernel: project(&format!("{part}.kernel_projection"), kernel_rows, hidden),
        };
        let keys = project("self_attn.k_proj", kv_width, hidden);
        let values = project("self_attn.v_proj", kv_width, hidden);
        reference::DraftLayer {
            attention_norm: norm("input_layernorm", hidden),
            attention_conv: conv("attention_conv"),
            query: project("self_attn.q_proj", width, hidden),
            key_value: [keys, values].concat(),
            query_norm: norm("self_attn.q_norm", head),
            key_norm: norm("self_attn.k_norm", head),
            output: project("self_attn.o_proj", hidden, width),
            mlp_norm: norm("post_attention_layernorm", hidden),
            mlp_conv: conv("mlp_conv"),
            gate: project("mlp.gate_proj", mlp_width, hidden),
            up: project("mlp.up_proj", mlp_width, hidden),
            down: project("mlp.down_proj", hidden, mlp_width),
        }
    };
    let captured = dims.captured_layers.len() * hidden;
    reference::Draft {
        context: rounded("fc", hidden, captured),
        context_norm: floats("hidden_norm.weight", &[hidden]),
        layers: (0..dims.layers).map(layer).collect(),
        norm: floats("norm.weight", &[hidden]),
        rules: reference::DraftRules {
            inverse_frequencies: dims.inverse_frequencies(),
            window: dims.window as usize,
            causal: dims.causal,
            epsilon: dims.norm_epsilon.value(),
        },
    }
}

/// The logits of the candidates of `lattice`, from the reference's rows and
/// the target's stored embedding and head.
fn reference_logits(
    m6: &M6,
    draft: &reference::Draft,
    dims: &DraftDimensions,
    captured: &[f32],
    anchor: u32,
    lattice: &Lattice,
) -> Vec<f32> {
    let hidden = dims.hidden as usize;
    let mut histories = vec![AttentionHistory::default(); draft.layers.len()];
    draft.follow(&mut histories, captured);
    let masks = (1..DRAFT_ROWS).map(|_| dims.mask_token as usize);
    let tokens = std::iter::once(anchor as usize).chain(masks);
    let embedded = m6.stored("token_embd.weight", hidden, tokens);
    let embedded: Vec<f32> = to_bf16(&embedded).into_iter().map(bf16_to_f32).collect();
    let rows = draft.propose(&histories, &embedded);
    // Each row says its own token: the anchor's, already known, is unread.
    let rows = rows.chunks_exact(hidden).skip(1);
    let positions = rows.zip(lattice.tokens.chunks(WIDTH));
    positions
        .flat_map(|(row, tokens)| {
            let ids = tokens.iter().map(|&t| t as usize);
            let head = m6.stored("output.weight", hidden, ids);
            let logits = reference::project(row, &head, hidden);
            logits.into_iter().map(|(x, _)| x)
        })
        .collect()
}

/// What the draft proposes after the target's `captured` rows.
fn propose(
    m6: &M6,
    (model, draft): (&Model, &Draft),
    captured: &Buffer,
    tokens: &[u32],
    anchor: u32,
    scratch: &DraftScratch,
) -> Lattice {
    let device = &m6.device;
    let mut context = draft.context(device).unwrap();
    m6.run(|graph| {
        draft
            .follow(graph, device, &mut context, captured, 0, tokens, scratch)
            .unwrap();
        draft
            .propose(graph, device, model, &context, anchor, scratch)
            .unwrap();
    });
    draft.lattice(scratch).unwrap()
}

#[test]
#[ignore = "needs the draft (SPLASH_RUST_DRAFT) and the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn the_draft_proposes_upstreams_tokens() {
    let m6 = M6::open();
    let device = &m6.device;
    let folder = PathBuf::from(std::env::var("SPLASH_RUST_DRAFT").expect("set SPLASH_RUST_DRAFT"));
    let model = Model::load(device, &m6.file).unwrap();
    let draft = Draft::load(device, &folder, &m6.file, &model).unwrap();
    let dims = &draft.dims;
    let tokens = STARTS[2] as u32;
    let scratch = model.scratch(device, 1, MAX_PROMPT_ROWS, tokens).unwrap();
    let scratch = model
        .capturing(device, scratch, &dims.captured_layers, MAX_PROMPT_ROWS)
        .unwrap();
    let passes = draft.scratch(device, MAX_PROMPT_ROWS).unwrap();
    let ids = words("long/ids.u32", u32::from_le_bytes);
    let width = dims.captured_layers.len() * dims.hidden as usize;
    for start in STARTS {
        let mut states = States::new(device, &model.dims, 1, tokens).unwrap();
        let step = model.prompt(device, &mut states, 0, &ids[..start]).unwrap();
        m6.run(|g| model.decode(g, &step, &scratch).unwrap());
        let ours = &scratch.captures().unwrap().rows;
        let theirs = words(
            &format!("draft/start_{start}.captures.bf16"),
            u16::from_le_bytes,
        );
        assert_eq!(theirs.len(), start * width);
        let got = read_bf16(&ours.view(0, 2 * theirs.len()).unwrap());
        let want: Vec<f32> = theirs.iter().map(|&w| bf16_to_f32(w)).collect();
        let error = relative_error(&got, &want, dims.hidden as usize);
        println!("after {start}: captured rows off by at most {error}");
        assert!(error == 0.0, "captures after {start}");

        let (lattice, anchor) = upstream_lattice(start);
        assert_eq!(anchor, ids[start]);
        let both = (&model, &draft);
        let theirs = device.buffer_with(&theirs).unwrap();
        let proposed = propose(&m6, both, &theirs, &ids[..start], anchor, &passes);
        assert_agrees(
            &format!("after {start}, its rows"),
            &proposed,
            &lattice,
            0.0,
        );
        let own = propose(&m6, both, ours, &ids[..start], anchor, &passes);
        assert_agrees(&format!("after {start}, our rows"), &own, &lattice, 0.0);

        if start == REFERENCE_START {
            let reference = reference_draft(&folder, dims);
            let logits = reference_logits(&m6, &reference, dims, &want, anchor, &proposed);
            let worst = proposed.logits.iter().zip(&logits);
            let worst = worst.map(|(g, w)| (g - w).abs()).fold(0.0, f32::max);
            println!("after {start}: logits off the reference's by at most {worst}");
            assert!(worst <= 0.2, "the reference's logits after {start}");
        }
    }
}
