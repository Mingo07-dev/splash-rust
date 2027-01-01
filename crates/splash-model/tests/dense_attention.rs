//! Muse Glimmer's attention on constructed rows and pages, which needs no
//! model, against the CPU attention.
//!
//! After histories of up to 512K tokens: `cargo test -p splash-model --release
//! --test dense_attention -- --ignored --nocapture`

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::rows::{ProjectionRows, noise, run};
use common::{read_bf16, relative_error, to_bf16};
use splash_metal::{Buffer, Device};
use splash_model::float::bf16_round;
use splash_model::glimmer::kv::LayerKind::{Full, Sliding};
use splash_model::glimmer::kv::{KvStates, KvStep, LayerKind, MOST_TOKENS};
use splash_model::ops::{
    Block, DENSE_ATTENTION_PACKED, DenseAttentionScratch, ProjectionInput, Tree, dense_attention,
};
use splash_model::reference::{AttentionHistory, GlimmerAttention};

const PACKED: usize = DENSE_ATTENTION_PACKED as usize;
const WIDTH: usize = 4096;
const HEAD: usize = 128;
const KV_WIDTH: usize = 2 * HEAD;
const PAGE: usize = 32;
/// Layers in no regular order, of which the tests run the last of each kind.
const KINDS: [LayerKind; 5] = [Sliding, Sliding, Full, Sliding, Full];
const LAYERS: [u32; 2] = [3, 4];
/// As many full layers as the model has, whose pages then take two extents in
/// the longest lanes.
const LONG_KINDS: [LayerKind; 14] = {
    let mut kinds = [Full; 14];
    kinds[0] = Sliding;
    kinds
};
/// Error of a head's row, relative to its norm.
const KEY_ERROR: f32 = 1e-2;
const HIDDEN_ERROR: f32 = 1e-2;

/// Lanes of tokens with random keys and values, the same in all the tests'
/// layers.
struct Fixture {
    device: Device,
    kinds: &'static [LayerKind],
    /// Those whose pages have the tokens.
    layers: &'static [u32],
    states: KvStates,
    histories: Vec<AttentionHistory>,
    norms: [Vec<f32>; 2],
    bound_norms: [Buffer; 2],
    inverse_frequencies: Vec<f32>,
    scratch: DenseAttentionScratch,
}

impl Fixture {
    /// Lanes of as many tokens as `histories` says, with room for `rows` more.
    fn new(histories: &[usize], rows: usize) -> Self {
        Self::of(&KINDS, &LAYERS, histories, rows)
    }

    /// The same of `layers` among those of `kinds`.
    fn of(
        kinds: &'static [LayerKind],
        layers: &'static [u32],
        histories: &[usize],
        rows: usize,
    ) -> Self {
        let device = Device::new().unwrap();
        let most = *histories.iter().max().unwrap();
        let tokens = (most + rows) as u32;
        let frequency = |pair: usize| 500_000f64.powf(-(pair as f64) / 64.0) as f32;
        let inverse_frequencies: Vec<f32> = (0..64).map(frequency).collect();
        let lanes = histories.len();
        let states = KvStates::new(&device, kinds, &inverse_frequencies, lanes, tokens);
        // Queries as large as the model's make some scores stand out.
        let norms = [(11, 2.0), (12, 1.0)].map(|(seed, middle)| {
            let around = noise(HEAD, seed, 0.5);
            around.iter().map(|w| w + middle).collect::<Vec<f32>>()
        });
        let mut fixture = Self {
            bound_norms: norms.each_ref().map(|n| device.buffer_with(n).unwrap()),
            norms,
            inverse_frequencies,
            scratch: DenseAttentionScratch::new(&device, lanes, rows as u32, tokens).unwrap(),
            states: states.unwrap(),
            histories: Vec::new(),
            device,
            kinds,
            layers,
        };
        for (lane, &tokens) in histories.iter().enumerate() {
            fixture.fill(lane, tokens);
        }
        fixture
    }

    /// Writes random keys and values into a lane's first pages.
    fn fill(&mut self, lane: usize, tokens: usize) {
        let row = |seed: usize, scale| -> Vec<f32> {
            let row = noise(KV_WIDTH, seed as u64, scale);
            row.into_iter().map(bf16_round).collect()
        };
        let rows = |kind: usize, scale| -> Vec<Vec<f32>> {
            let seed = |token| ((lane * 2 + kind) << 32) + token * 7919 + 1;
            (0..tokens).map(|token| row(seed(token), scale)).collect()
        };
        let history = AttentionHistory {
            keys: rows(0, 1.7),
            values: rows(1, 3.0),
        };
        let pages = history.keys.chunks(PAGE).zip(history.values.chunks(PAGE));
        for (page, (keys, values)) in pages.enumerate() {
            let mut page_rows = [vec![0u16; PAGE * KV_WIDTH], vec![0u16; PAGE * KV_WIDTH]];
            for (token, (key, value)) in keys.iter().zip(values).enumerate() {
                for column in 0..KV_WIDTH {
                    let [key_at, value_at] = slots(token, column);
                    page_rows[0][key_at] = to_bf16(&key[column..=column])[0];
                    page_rows[1][value_at] = to_bf16(&value[column..=column])[0];
                }
            }
            for &layer in self.layers {
                let buffers = self.states.page(lane, layer, page as u32).unwrap();
                buffers[0].write(&page_rows[0]).unwrap();
                buffers[1].write(&page_rows[1]).unwrap();
            }
        }
        let mut left = tokens as u32;
        while left > 0 {
            let rows = left.min(2048);
            let block = Block::prompt(&self.device, rows).unwrap();
            let step = self.states.prefill(&self.device, lane, block).unwrap();
            self.states.keep_prefill(&step);
            left -= rows;
        }
        self.histories.push(history);
    }

    fn reference(&self, layer: u32) -> GlimmerAttention {
        GlimmerAttention {
            kind: self.kinds[layer as usize],
            query_norm: self.norms[0].clone(),
            key_norm: self.norms[1].clone(),
            inverse_frequencies: self.inverse_frequencies.clone(),
        }
    }

    /// Runs a layer over the step's `packed` rows, into each of `outputs`.
    fn attend(&self, step: &KvStep, layer: u32, packed: &[f32], outputs: &[ProjectionInput]) {
        let packed = self.device.buffer_with(&to_bf16(packed)).unwrap();
        let [query, key] = &self.bound_norms;
        run(&self.device, |g| {
            step.rope_tables(g);
            for &output in outputs {
                let norms = [query, key];
                dense_attention(g, step, layer, norms, &packed, output, &self.scratch).unwrap();
            }
        });
    }

    /// The same, giving the output rows.
    fn attended(&self, step: &KvStep, layer: u32, packed: &[f32]) -> Vec<f32> {
        let rows = packed.len() / PACKED;
        let output = ProjectionRows::new(&self.device, WIDTH, rows);
        self.attend(step, layer, packed, &[output.plain()]);
        output.values(rows)
    }

    /// The next step of lane 0, a row apart for each of `packed`.
    fn chain(&mut self, packed: &[f32]) -> KvStep {
        let rows = Tree::chain((packed.len() / PACKED) as u32).unwrap();
        let block = Block::rows_apart(&self.device, &[rows]).unwrap();
        self.states.step(&self.device, &[0], block).unwrap()
    }

    /// The keys and values of a token in the lane's pages.
    fn stored(&self, lane: usize, layer: u32, token: usize) -> [Vec<f32>; 2] {
        let page = self.states.page(lane, layer, (token / PAGE) as u32);
        let [keys, values] = page.unwrap().map(|b| read_bf16(&b));
        let at = |column| slots(token % PAGE, column);
        [
            (0..KV_WIDTH).map(|c| keys[at(c)[0]]).collect(),
            (0..KV_WIDTH).map(|c| values[at(c)[1]]).collect(),
        ]
    }
}

/// Where a page has a token's key and value of a column of both heads:
/// `[head][token][dimension]` and `[head][dimension][token]`.
fn slots(token: usize, column: usize) -> [usize; 2] {
    let (head, dimension) = (column / HEAD, column % HEAD);
    [
        (head * PAGE + token) * HEAD + dimension,
        (head * HEAD + dimension) * PAGE + token,
    ]
}

/// Packed rows of a step: random queries and gates, keys and values. Those of
/// every second row are as small as the epsilon of the heads' norms.
fn packed_rows(rows: usize, seed: u64) -> Vec<f32> {
    let row = |row: usize| {
        let scale = [3.0, 3e-3][row % 2];
        noise(PACKED, seed << 32 | row as u64, scale)
    };
    (0..rows).flat_map(row).map(bf16_round).collect()
}

/// Checks a step of a lane's `rows` rows after `tokens` tokens, of which it
/// compares one in `stride` and the last with the CPU's.
fn check(fixture: &Fixture, step: &KvStep, layer: u32, rows: usize, stride: usize) -> [f32; 2] {
    let lane = step.lanes[0].lane;
    let tokens = step.lanes[0].committed as usize;
    let label = format!("layer {layer}, {rows} rows after {tokens}");
    let packed = packed_rows(rows, rows as u64);
    let [plain, tabulated] = [0; 2].map(|_| ProjectionRows::new(&fixture.device, WIDTH, rows));
    let outputs = [plain.plain(), tabulated.tabulated()];
    fixture.attend(step, layer, &packed, &outputs);
    let got = plain.values(rows);
    assert!(tabulated.values(rows) == got, "{label}: with a table");
    assert!(
        tabulated.table_is_of_rows(&fixture.device),
        "{label}: its table"
    );

    let reference = fixture.reference(layer);
    let mut history = fixture.histories[lane].clone();
    let mut worst = [0f32; 2];
    let packed_row = |row: usize| &packed[row * PACKED..][..PACKED];
    for row in 0..rows {
        reference.push(&mut history, packed_row(row));
    }
    for row in (0..rows).step_by(stride).chain([rows - 1]) {
        let position = tokens + row;
        let [keys, values] = fixture.stored(lane, layer, position);
        assert!(values == history.values[position], "{label}: value {row}");
        let key_error = relative_error(&keys, &history.keys[position], HEAD);
        assert!(key_error < KEY_ERROR, "{label}: key {row}: {key_error}");
        let want = reference.read(&history, packed_row(row), position);
        let error = relative_error(&got[row * WIDTH..][..WIDTH], &want, HEAD);
        assert!(error < HIDDEN_ERROR, "{label}: row {row}: {error}");
        worst = [worst[0].max(key_error), worst[1].max(error)];
    }
    worst
}

/// Steps of a lane of `tokens` tokens beside a longer one.
fn check_history(tokens: usize) {
    let mut fixture = Fixture::new(&[tokens + 40, tokens], 2048);
    let mut worst = [0f32; 2];
    for layer in LAYERS {
        for (rows, prompt, stride) in [
            (1, false, 1),
            (8, false, 1),
            (100, true, 33),
            (2048, true, 211),
        ] {
            let Fixture { device, states, .. } = &mut fixture;
            let step = if prompt {
                let block = Block::prompt(device, rows).unwrap();
                states.prefill(device, 1, block)
            } else {
                let block = Block::chains(device, &[rows]).unwrap();
                states.step(device, &[1], block)
            };
            let errors = check(&fixture, &step.unwrap(), layer, rows as usize, stride);
            worst = [0, 1].map(|i| worst[i].max(errors[i]));
        }
    }
    println!("after {tokens} tokens: errors {worst:?} of keys and rows");
}

#[test]
fn rows_read_what_the_cpu_reads_after_short_histories() {
    [1, 31, 33].into_iter().for_each(check_history);
}

#[test]
fn rows_read_what_the_cpu_reads_where_the_window_begins_to_slide() {
    [2047, 2048, 2049].into_iter().for_each(check_history);
}

#[test]
fn rows_read_what_the_cpu_reads_after_5000_tokens() {
    check_history(5000);
}

/// Past the end of the pages' first extent, and to the most tokens of a lane.
#[test]
#[ignore = "takes a minute in a release build, and 4 GB"]
fn rows_read_what_the_cpu_reads_after_long_histories() {
    const LAST: u32 = LONG_KINDS.len() as u32 - 1;
    for tokens in [261_120, MOST_TOKENS as usize - 2048] {
        let mut fixture = Fixture::of(&LONG_KINDS, &[LAST], &[tokens], 2048);
        for (rows, prompt) in [(1, false), (8, false), (2048, true)] {
            let Fixture { device, states, .. } = &mut fixture;
            let step = if prompt {
                states.prefill(device, 0, Block::prompt(device, rows).unwrap())
            } else {
                states.step(device, &[0], Block::chains(device, &[rows]).unwrap())
            };
            let errors = check(&fixture, &step.unwrap(), LAST, rows as usize, 1000);
            println!("{rows} rows after {tokens} tokens: errors {errors:?} of keys and rows");
        }
    }
}

#[test]
fn a_row_apart_equals_the_row_alone() {
    for histories in [[1, 33], [2045, 5000]] {
        let mut fixture = Fixture::new(&histories, 16);
        for layer in LAYERS {
            let packed = packed_rows(8, 21);
            // Lane 1's five rows, then lane 0's three.
            let lanes = [(1, 5), (0, 3)];
            let trees = lanes.map(|(_, rows)| Tree::chain(rows).unwrap());
            let block = Block::rows_apart(&fixture.device, &trees).unwrap();
            let step = fixture.states.step(&fixture.device, &[1, 0], block);
            let apart = fixture.attended(&step.unwrap(), layer, &packed);

            let packed_rows = packed.as_chunks::<PACKED>().0.iter();
            let mut rows = packed_rows.zip(apart.as_chunks::<WIDTH>().0);
            for (lane, count) in lanes {
                let before = fixture.states.checkpoint(lane).unwrap();
                for row in 0..count {
                    let block = Block::chains(&fixture.device, &[1]).unwrap();
                    let step = fixture.states.step(&fixture.device, &[lane], block);
                    let step = step.unwrap();
                    let (packed, apart) = rows.next().unwrap();
                    let alone = fixture.attended(&step, layer, packed);
                    assert!(alone == *apart, "layer {layer}: row {row} of lane {lane}");
                    let Fixture { device, states, .. } = &mut fixture;
                    run(device, |g| states.accept(device, g, &step, &[1]).unwrap());
                }
                fixture.states.restore(lane, &before).unwrap();
            }
        }
    }
}

/// Where a step's rows pass the end of a page, and of the sliding layers' ring.
#[test]
fn rows_a_step_gives_up_leave_no_trace() {
    for tokens in [28, 5116] {
        let mut fixture = Fixture::new(&[tokens], 16);
        let (first, second) = (packed_rows(8, 31), packed_rows(8, 32));
        let before = fixture.states.checkpoint(0).unwrap();
        for layer in LAYERS {
            // Three rows are kept, one a step or the first of eight.
            let kept = first[..3 * PACKED].chunks(PACKED).map(|row| (row, 1));
            let [alone, drafted] =
                [kept.collect(), vec![(&first[..], 0b111)]].map(|steps: Vec<(&[f32], u32)>| {
                    fixture.states.restore(0, &before).unwrap();
                    for (packed, path) in steps {
                        let step = fixture.chain(packed);
                        fixture.attended(&step, layer, packed);
                        let Fixture { device, states, .. } = &mut fixture;
                        run(device, |g| {
                            states.accept(device, g, &step, &[path]).unwrap()
                        });
                    }
                    let step = fixture.chain(&second);
                    fixture.attended(&step, layer, &second)
                });
            assert!(alone == drafted, "layer {layer} after {tokens}");
        }
    }
}

#[test]
fn rows_apart_that_do_not_follow_each_other_are_refused() {
    let mut fixture = Fixture::new(&[33], 16);
    let trees = [Tree::after(&[0, 0]).unwrap()];
    let block = Block::rows_apart(&fixture.device, &trees).unwrap();
    let step = fixture.states.step(&fixture.device, &[0], block).unwrap();
    let packed = fixture.device.buffer_with(&vec![0u16; 3 * PACKED]).unwrap();
    let output = ProjectionRows::new(&fixture.device, WIDTH, 3);
    let [query, key] = &fixture.bound_norms;
    let mut graph = splash_metal::CommandGraph::new();
    let refused = dense_attention(
        &mut graph,
        &step,
        LAYERS[0],
        [query, key],
        &packed,
        output.plain(),
        &fixture.scratch,
    );
    assert!(refused.is_err());
}
