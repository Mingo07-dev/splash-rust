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

use common::draft::{STARTS, Upstream, WIDTH, assert_agrees, propose};
use common::*;
use splash_model::affine::{dequantize_affine4, quantize_affine4};
use splash_model::draft::{Draft, DraftDimensions};
use splash_model::float::bf16_to_f32;
use splash_model::ops::{DRAFT_ROWS, Lattice, MAX_PROMPT_ROWS};
use splash_model::qwen4::graph::{Model, States};
use splash_model::reference::{self, AttentionHistory};
use splash_model::safetensors::SafetensorsFile;
use splash_model::target::TargetModel;

/// The one the reference, slow, follows too.
const REFERENCE_START: usize = 100;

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
    let frequency = |pair| dims.rope_theta.powf(-(pair as f32) / (head / 2) as f32);
    reference::Draft {
        context: rounded("fc", hidden, captured),
        context_norm: floats("hidden_norm.weight", &[hidden]),
        layers: (0..dims.layers).map(layer).collect(),
        norm: floats("norm.weight", &[hidden]),
        rules: reference::DraftRules {
            inverse_frequencies: (0..head / 2).map(frequency).collect(),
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
    let ids = oracle_ids(tokens as usize + 1);
    let width = dims.captured_layers.len() * dims.hidden as usize;
    for start in STARTS {
        let mut states = States::new(device, &model.dims, 1, tokens).unwrap();
        let step = model
            .prompt(device, &mut states, 0, &ids[..start], &[])
            .unwrap();
        m6.run(|g| model.decode(g, &step, &scratch).unwrap());
        let ours = &scratch.captures().unwrap().rows;
        let upstream = Upstream::read("", start);
        let (theirs, anchor) = (&upstream.captured, upstream.anchor);
        assert_eq!(theirs.len(), start * width);
        let got = read_bf16(&ours.view(0, 2 * theirs.len()).unwrap());
        let want: Vec<f32> = theirs.iter().map(|&w| bf16_to_f32(w)).collect();
        let error = relative_error(&got, &want, dims.hidden as usize);
        println!("after {start}: captured rows off by at most {error}");
        assert!(error == 0.0, "captures after {start}");

        assert_eq!(anchor, ids[start]);
        let both = (&model, &draft);
        let theirs = device.buffer_with(theirs).unwrap();
        let proposed = propose(device, both, &theirs, &ids[..start], anchor, &passes);
        assert_agrees(
            &format!("after {start}, its rows"),
            &proposed,
            &upstream.lattice,
            0.0,
        );
        let own = propose(device, both, ours, &ids[..start], anchor, &passes);
        assert_agrees(
            &format!("after {start}, our rows"),
            &own,
            &upstream.lattice,
            0.0,
        );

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
