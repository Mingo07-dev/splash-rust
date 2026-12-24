//! M6's GDN layers over decode steps, against the CPU recurrence.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-model --release --test m6_gdn -- --ignored`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::*;
use splash_metal::Buffer;
use splash_model::ops::{Block, LinearOps, PACKED_STRIDE};
use splash_model::qwen4::dimensions::QWEN4_35B;
use splash_model::qwen4::layers::GdnLayer;
use splash_model::qwen4::state::{GdnLayout, GdnStates};
use splash_model::qwen4::weights::{GdnWeights, MixerWeights};
use splash_model::reference::GdnState;
use splash_model::selection::RowMode;

const QKV: usize = 8192;
const VALUES: usize = 4096;
/// Columns of a packed row, and from one to the next.
const PACKED: usize = 12352;
const STRIDE: usize = PACKED_STRIDE as usize;
const HEAD: usize = 128;
/// Error of a head's row or state, relative to its norm. A head's beta is one
/// bf16 number: where the kernel's rounds to the neighbour of the reference's,
/// the row's whole write is off by up to 1/128.
const HIDDEN_ERROR: f32 = 1e-2;
const STATE_ERROR: f32 = 1e-2;

/// Rows a lane steps and how many of them it accepts.
type LaneStep = (u32, u32);

/// What one step left: its rows, then each lane's part of the cell written.
#[derive(PartialEq)]
struct Outcome {
    packed: Vec<f32>,
    hidden: Vec<f32>,
    output: Vec<f32>,
    cells: Vec<GdnState>,
}

fn gdn_weights(m6: &M6, layer: u32) -> GdnWeights {
    match m6.loader().layer(layer).unwrap().mixer {
        MixerWeights::Gdn(weights) => weights,
        MixerWeights::Attention(_) => panic!("layer {layer} is an attention layer"),
    }
}

fn cell_state(cell: &Buffer, layout: &GdnLayout, index: usize) -> GdnState {
    let part = |offset, bytes| cell.view(offset, bytes).unwrap();
    let recurrent = layout.convolution_state() + index * layout.recurrent_layer;
    GdnState {
        history: read_bf16(&part(index * layout.convolution_layer, 3 * QKV * 2)),
        memory: part(recurrent, VALUES * HEAD * 4).read().unwrap(),
    }
}

/// Runs the steps from empty states, each on rows of its own.
fn run(m6: &M6, weights: &GdnWeights, layer: u32, steps: &[Vec<LaneStep>]) -> Vec<Outcome> {
    let index = QWEN4_35B.gdn_index(layer);
    let layer = GdnLayer {
        weights,
        index,
        linear: LinearOps {
            cores: m6.device.capabilities().gpu_cores,
            mode: RowMode::Shared,
        },
    };
    let count = |lanes: &[LaneStep]| lanes.iter().map(|l| l.0).sum::<u32>();
    let most = steps.iter().map(|lanes| count(lanes)).max().unwrap();
    let total: u32 = steps.iter().map(|lanes| count(lanes)).sum();
    let inputs = sample(total as usize, HIDDEN, 1.0);
    let scratch = GdnLayer::scratch(&[layer], &m6.device, most).unwrap();
    let lanes: Vec<usize> = (0..steps[0].len()).collect();
    let mut states = GdnStates::new(&m6.device, &QWEN4_35B, lanes.len()).unwrap();

    let mut first = 0;
    let mut outcomes = Vec::new();
    for lane_steps in steps {
        let rows: Vec<u32> = lane_steps.iter().map(|l| l.0).collect();
        let count = count(lane_steps) as usize;
        let mut input = inputs[first * HIDDEN..][..count * HIDDEN].to_vec();
        first += count;
        input.resize(count.next_multiple_of(8) * HIDDEN, 0.0);
        let input = m6.device.buffer_with(&to_bf16(&input)).unwrap();
        let output = m6.bf16(count.next_multiple_of(8) * HIDDEN);
        let block = Block::chains(&m6.device, &rows).unwrap();
        let step = states.step(&lanes, block).unwrap();
        m6.run(|g| layer.decode(g, &step, &input, &output, &scratch).unwrap());

        let rows_of = |buffer: &Buffer, columns: usize| {
            read_bf16(&buffer.view(0, count * columns * 2).unwrap())
        };
        let cells = step.lanes.iter();
        outcomes.push(Outcome {
            packed: rows_of(&scratch.packed, STRIDE),
            hidden: rows_of(&scratch.hidden, VALUES),
            output: rows_of(&output, HIDDEN),
            cells: cells
                .map(|l| cell_state(&l.next, &step.layout, index as usize))
                .collect(),
        });
        for (lane, &(_, accepted)) in lane_steps.iter().enumerate() {
            states.accept(lane, (1 << accepted) - 1).unwrap();
        }
    }
    outcomes
}

/// Checks the steps' states and rows, each from what the GPU projected for it.
/// `tables`: whether the layer's output projection reads a table, which the
/// recurrence then fills, from three rows on.
fn check(m6: &M6, layer: u32, tables: bool, steps: &[Vec<LaneStep>]) {
    let weights = gdn_weights(m6, layer);
    let linear = LinearOps {
        cores: m6.device.capabilities().gpu_cores,
        mode: RowMode::Shared,
    };
    let tabulated = [1, 3].map(|rows| linear.takes_table(&[&weights.output], rows).unwrap());
    assert_eq!(tabulated, [false, tables], "layer {layer}: tables");
    let outcomes = run(m6, &weights, layer, steps);
    let again = run(m6, &weights, layer, steps);
    assert!(outcomes == again, "layer {layer}: a second run differs");

    let packed_rows = [&weights.qkv, &weights.gate, &weights.beta_alpha];
    assert_eq!(
        packed_rows.iter().map(|p| p.rows).sum::<u32>(),
        PACKED as u32
    );
    let reference = reference_gdn(m6, layer);
    let checked: Vec<usize> = (0..HIDDEN).step_by(7).collect();
    let name = format!("blk.{layer}.ssm_out.weight");
    let dense = m6.stored(&name, VALUES, checked.iter().copied());
    let mut states = vec![GdnState::new(&QWEN4_35B); steps[0].len()];
    let (mut worst_hidden, mut worst_state) = (0f32, 0f32);
    for (number, (lanes, outcome)) in steps.iter().zip(&outcomes).enumerate() {
        let label = format!("layer {layer}, step {number}");
        let mut packed = outcome.packed.as_chunks::<STRIDE>().0.iter();
        let mut hidden = outcome.hidden.as_chunks::<VALUES>().0.iter();
        for (lane, &(rows, accepted)) in lanes.iter().enumerate() {
            // The cell a step writes is the state before its rows.
            let cell = &outcome.cells[lane];
            assert_eq!(cell.history, states[lane].history, "{label}: history");
            let error = relative_error(&cell.memory, &states[lane].memory, HEAD * HEAD);
            assert!(error <= STATE_ERROR, "{label}, lane {lane}: state {error}");
            worst_state = worst_state.max(error);

            let mut ahead = states[lane].clone();
            for row in 0..rows {
                let want = reference.step(&mut ahead, &packed.next().unwrap()[..PACKED]);
                let error = relative_error(hidden.next().unwrap(), &want, HEAD);
                assert!(
                    error <= HIDDEN_ERROR,
                    "{label}, lane {lane}, row {row}: {error}"
                );
                worst_hidden = worst_hidden.max(error);
                if row + 1 == accepted {
                    states[lane] = ahead.clone();
                }
            }
        }
        assert_projects(
            &label,
            &outcome.output,
            &outcome.hidden,
            &dense,
            HIDDEN,
            &checked,
            BF16_ERROR,
        );
    }
    println!("layer {layer}: hidden {worst_hidden:e}, state {worst_state:e}");
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn single_rows_then_blocks_follow_the_recurrence() {
    let m6 = M6::open();
    let mut steps = vec![vec![(1, 1)]; 16];
    // Wide and narrow blocks, of which a part is kept, and a row to see the
    // last one folded in.
    steps.extend([(16, 10), (3, 3), (8, 2), (2, 2), (1, 1)].map(|s| vec![s]));
    check(&m6, 0, true, &steps);
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn lanes_of_one_step_keep_to_their_own_states() {
    let m6 = M6::open();
    let steps = [
        vec![(1, 1), (5, 4), (2, 1)],
        vec![(12, 9), (1, 1), (3, 3)],
        vec![(1, 1), (1, 1), (1, 1)],
    ];
    check(&m6, 5, true, &steps);
}

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn a_float_output_projection_takes_the_rows() {
    let m6 = M6::open();
    let steps = [(1, 1), (16, 10), (3, 3), (9, 4), (1, 1)].map(|s| vec![s]);
    check(&m6, 8, false, &steps);
}

/// The prompt's chunks, each continued from the cell before, and one decode row
/// after them, against the recurrence.
#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn a_prompt_goes_into_the_state_at_once() {
    let m6 = M6::open();
    for (number, chunks) in [(0, vec![2, 40, 130, 1]), (8, vec![100, 9])] {
        let weights = gdn_weights(&m6, number);
        let layer = GdnLayer {
            weights: &weights,
            index: QWEN4_35B.gdn_index(number),
            linear: LinearOps {
                cores: m6.device.capabilities().gpu_cores,
                mode: RowMode::Shared,
            },
        };
        let most = *chunks.iter().max().unwrap();
        let scratch = GdnLayer::scratch(&[layer], &m6.device, most).unwrap();
        let mut states = GdnStates::new(&m6.device, &QWEN4_35B, 1).unwrap();
        let reference = reference_gdn(&m6, number);
        let mut want = GdnState::new(&QWEN4_35B);
        let (mut worst_hidden, mut worst_state) = (0f32, 0f32);
        for rows in chunks {
            let count = rows as usize;
            let mut input = sample(count, HIDDEN, 1.0);
            input.resize(count.next_multiple_of(8) * HIDDEN, 0.0);
            let input = m6.device.buffer_with(&to_bf16(&input)).unwrap();
            let output = m6.bf16(count.next_multiple_of(8) * HIDDEN);
            let step = states.prefill(0, rows).unwrap();
            m6.run(|g| layer.prefill(g, &step, &input, &output, &scratch).unwrap());
            states.keep_prefill(0);

            let packed = read_bf16(&scratch.packed);
            let hidden = read_bf16(&scratch.hidden);
            for row in 0..count {
                let ahead = reference.step(&mut want, &packed[row * STRIDE..][..PACKED]);
                let got = &hidden[row * VALUES..][..VALUES];
                worst_hidden = worst_hidden.max(relative_error(got, &ahead, HEAD));
            }
            let cell = cell_state(&step.next, &step.layout, layer.index as usize);
            assert_eq!(cell.history, want.history, "layer {number}, {rows} rows");
            worst_state = worst_state.max(relative_error(&cell.memory, &want.memory, HEAD * HEAD));
        }

        let mut input = sample(1, HIDDEN, 1.0);
        input.resize(8 * HIDDEN, 0.0);
        let input = m6.device.buffer_with(&to_bf16(&input)).unwrap();
        let output = m6.bf16(8 * HIDDEN);
        let block = Block::chains(&m6.device, &[1]).unwrap();
        let step = states.step(&[0], block).unwrap();
        m6.run(|g| layer.decode(g, &step, &input, &output, &scratch).unwrap());
        let ahead = reference.step(&mut want, &read_bf16(&scratch.packed)[..PACKED]);
        let got = &read_bf16(&scratch.hidden)[..VALUES];
        worst_hidden = worst_hidden.max(relative_error(got, &ahead, HEAD));

        println!("layer {number}: hidden {worst_hidden:e}, state {worst_state:e}");
        assert!(worst_hidden <= HIDDEN_ERROR, "layer {number}: hidden");
        assert!(worst_state <= STATE_ERROR, "layer {number}: state");
    }
}
