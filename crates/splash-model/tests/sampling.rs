//! The selection of tokens from constructed logits, which need no model,
//! against the CPU reference.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::ops::Range;

use common::{assert_close, sample};
use splash_metal::{Buffer, CommandGraph, Device};
use splash_model::ops::{LaneRows, PENALTY_PROMPT, SamplingScratch, select};
use splash_model::qwen4::dimensions::QWEN4_35B;
use splash_model::reference::{self, distribution, draw};
use splash_model::sampling::{Random, Sampling, UNIFORMS};
use splash_model::{ModelError, Result};

const VOCABULARY: usize = QWEN4_35B.vocabulary as usize;
/// What rounding may move a cut or a draw by, as a share of the mass
/// (upstream's tests allow the same).
const MARGIN: f32 = 1e-5;
const WARM: Sampling = Sampling {
    temperature: 1.0,
    ..Sampling::GREEDY
};
const NONE: f32 = f32::NEG_INFINITY;

/// Logits rows and what selects from them.
struct Bench {
    device: Device,
    logits: Buffer,
    lanes: Vec<(LaneRows, Sampling)>,
    scratch: SamplingScratch,
}

impl Bench {
    /// Lanes of rows one after another.
    fn new(logits: &[f32], vocabulary: usize, lanes: &[(u32, Sampling)]) -> Self {
        let device = Device::new().unwrap();
        let mut first = 0;
        let lanes: Vec<_> = lanes
            .iter()
            .map(|&(rows, sampling)| {
                first += rows;
                let first = first - rows;
                (LaneRows { first, rows }, sampling)
            })
            .collect();
        assert_eq!(logits.len(), first as usize * vocabulary);
        let count = lanes.len() as u32;
        Self {
            logits: device.buffer_with(logits).unwrap(),
            scratch: SamplingScratch::new(&device, vocabulary as u32, count, first).unwrap(),
            device,
            lanes,
        }
    }

    fn rows(lane: LaneRows) -> Range<usize> {
        lane.first as usize..(lane.first + lane.rows) as usize
    }

    /// The token of every row, drawn with its lane's uniforms.
    fn select(&self, uniforms: &[[f32; UNIFORMS]]) -> Vec<Result<u32>> {
        self.scratch
            .uniforms
            .write(uniforms.as_flattened())
            .unwrap();
        let mut graph = CommandGraph::new();
        let (device, logits) = (&self.device, &self.logits);
        select(&mut graph, device, logits, &self.lanes, &self.scratch).unwrap();
        device.run(&graph).unwrap();
        let rows = self.lanes.iter().flat_map(|l| Self::rows(l.0));
        rows.map(|row| self.scratch.token(row as u32)).collect()
    }
}

/// The token one row gives.
fn drawn(logits: &[f32], sampling: Sampling, uniform: f32) -> Result<u32> {
    let bench = Bench::new(logits, logits.len(), &[(1, sampling)]);
    bench.select(&[[uniform; UNIFORMS]]).remove(0)
}

/// Rows with the long tail of a model's: Gumbel noise.
fn gumbel(rows: usize, vocabulary: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut random = Random::new(seed);
    let uniforms = std::iter::repeat_with(|| random.cycle()).flatten();
    uniforms
        .map(|u| -(-(u + 1e-8).ln()).ln() * scale)
        .take(rows * vocabulary)
        .collect()
}

#[test]
fn greedy_takes_the_lowest_of_equal_logits_in_every_lane() {
    let mut logits = sample(4, VOCABULARY, 5.0);
    // Ties inside a shard, across shards and at both ends of a row.
    let ties = [[70_001, 70_002], [9, 200_000], [0, VOCABULARY - 1]];
    for (row, ties) in ties.into_iter().enumerate() {
        for index in ties {
            logits[row * VOCABULARY + index] = 9.0;
        }
    }
    let bench = Bench::new(
        &logits,
        VOCABULARY,
        &[(1, Sampling::GREEDY), (3, Sampling::GREEDY)],
    );
    let want: Vec<u32> = logits
        .as_chunks::<VOCABULARY>()
        .0
        .iter()
        .map(|row| reference::argmax(row))
        .collect();
    assert_eq!(want[..3], [70_001, 9, 0]);
    let got = bench.select(&[[f32::NAN; UNIFORMS]; 2]);
    assert_eq!(
        got.into_iter().map(Result::unwrap).collect::<Vec<_>>(),
        want
    );
}

/// Tokens the row may give where rounding moves a cut or the draw.
fn near(logits: &[f32], sampling: Sampling, uniform: f32) -> Vec<u32> {
    let mut tokens = Vec::new();
    for shift in [-MARGIN, 0.0, MARGIN] {
        for (top_p, min_p) in [
            (sampling.top_p + shift, sampling.min_p),
            (sampling.top_p, sampling.min_p * (1.0 + shift)),
        ] {
            let kept = distribution(
                logits,
                &Sampling {
                    top_p,
                    min_p,
                    ..sampling
                },
            );
            let uniforms = [uniform - MARGIN, uniform, uniform + MARGIN];
            tokens.extend(uniforms.iter().filter_map(|&u| draw(&kept, u)));
        }
    }
    tokens
}

#[test]
fn eight_lanes_draw_each_by_its_own_sampling() {
    let (top_p, min_p) = (0.95, 0.05);
    let samplings = [
        WARM,
        Sampling::GREEDY,
        // The model's own.
        Sampling {
            top_p,
            top_k: 20,
            ..WARM
        },
        Sampling {
            top_p,
            temperature: 0.7,
            ..WARM
        },
        Sampling {
            min_p,
            temperature: 1.5,
            ..WARM
        },
        Sampling {
            top_k: 1000,
            ..WARM
        },
        // A choice of one, which draws nothing.
        Sampling { top_k: 1, ..WARM },
        Sampling {
            top_p: 0.5,
            min_p: 0.001,
            top_k: 300,
            temperature: 2.0,
            ..WARM
        },
    ];
    let lanes: Vec<_> = [1, 3, 4, 2, 3, 1, 2, 4]
        .into_iter()
        .zip(samplings)
        .collect();
    let mut logits = gumbel(20, VOCABULARY, 1.5, 11);
    // Many equal logits in some rows, bf16 values in a small range.
    let ties = sample(3, VOCABULARY, 4.0);
    for (row, ties) in [3, 5, 9].into_iter().zip(ties.as_chunks::<VOCABULARY>().0) {
        logits[row * VOCABULARY..][..VOCABULARY].copy_from_slice(ties);
    }
    let bench = Bench::new(&logits, VOCABULARY, &lanes);
    let row = |r: usize| &logits[r * VOCABULARY..][..VOCABULARY];
    let kept: Vec<_> = bench
        .lanes
        .iter()
        .flat_map(|&(lane, sampling)| Bench::rows(lane).map(move |r| (r, sampling)))
        .map(|(r, sampling)| match sampling.samples() {
            true => distribution(row(r), &sampling),
            false => vec![(reference::argmax(row(r)), 1.0)],
        })
        .collect();

    let mut randoms: Vec<_> = (0..8).map(Random::new).collect();
    let (mut draws, mut moved) = (0, 0);
    for _ in 0..25 {
        let mut uniforms: Vec<_> = randoms.iter_mut().map(Random::cycle).collect();
        for (lane, uniforms) in uniforms.iter_mut().enumerate() {
            if !samplings[lane].samples() {
                *uniforms = [f32::NAN; UNIFORMS];
            }
        }
        let tokens = bench.select(&uniforms);
        for (lane, &(rows, sampling)) in bench.lanes.iter().enumerate() {
            for (i, r) in Bench::rows(rows).enumerate() {
                let token = *tokens[r].as_ref().unwrap();
                let uniform = uniforms[lane][i];
                draws += 1;
                if !sampling.samples() {
                    assert_eq!(token, kept[r][0].0, "lane {lane}, row {r}");
                } else if Some(token) != draw(&kept[r], uniform) {
                    moved += 1;
                    let near = near(row(r), sampling, uniform);
                    assert!(
                        near.contains(&token),
                        "lane {lane}, row {r}: {token} of {near:?}"
                    );
                }
            }
        }
    }
    println!("{moved} of {draws} tokens at a boundary");
    assert!(moved * 20 <= draws, "{moved} of {draws} at a boundary");
}

#[test]
fn cuts_and_draws_fall_exactly_between_equal_tokens() {
    // Tokens in three shards, of which 700 and 701 share a thread's step.
    let mut logits = vec![NONE; 1000];
    for token in [3, 300, 700, 701] {
        logits[token] = 2.5;
    }
    let token = |sampling, uniform| drawn(&logits, sampling, uniform).unwrap();
    let uniforms = [0.0, 0.2499, 0.25, 0.5, 0.75, 0.9999];
    let got = uniforms.map(|u| token(WARM, u));
    assert_eq!(got, [3, 3, 300, 700, 701, 701]);
    // A half of four is the first two's weight, and must be exceeded.
    let half = Sampling { top_p: 0.5, ..WARM };
    assert_eq!([0.0, 0.5, 0.9999].map(|u| token(half, u)), [3, 300, 700]);
    let two = Sampling { top_k: 2, ..WARM };
    assert_eq!([0.4999, 0.5, 0.9999].map(|u| token(two, u)), [3, 300, 300]);
    assert_eq!(token(Sampling { min_p: 1.0, ..WARM }, 0.9999), 3);
    assert_eq!(token(Sampling::GREEDY, f32::NAN), 3);
    // Greedy passes over a NaN; a sampled row's mass would be one.
    logits[1] = f32::NAN;
    assert_eq!(drawn(&logits, Sampling::GREEDY, 0.0).unwrap(), 3);
}

#[test]
fn a_row_without_logits_to_choose_by_is_an_error() {
    for logits in [vec![NONE; 600], vec![f32::NAN; 600]] {
        for sampling in [WARM, Sampling::GREEDY] {
            let error = drawn(&logits, sampling, 0.5).unwrap_err();
            assert!(matches!(error, ModelError::NoToken(0)), "{error}");
        }
    }
}

#[test]
fn seeded_draws_follow_the_distribution() {
    let (vocabulary, tokens) = (512, [0, 31, 32, 255, 256, 400, 510, 511]);
    let mut row = vec![NONE; vocabulary];
    for (i, token) in tokens.into_iter().enumerate() {
        row[token] = i as f32 * 0.3;
    }
    let sampling = Sampling {
        temperature: 0.8,
        ..WARM
    };
    let bench = Bench::new(&row.repeat(8 * 16), vocabulary, &[(16, sampling); 8]);
    let mut randoms: Vec<_> = (0..8).map(|lane| Random::new(2026 + lane)).collect();
    let (rounds, mut counts) = (60, vec![0u32; vocabulary]);
    for _ in 0..rounds {
        let uniforms: Vec<_> = randoms.iter_mut().map(Random::cycle).collect();
        for token in bench.select(&uniforms) {
            counts[token.unwrap() as usize] += 1;
        }
    }
    let kept = distribution(&row, &sampling);
    let total: f64 = kept.iter().map(|k| k.1).sum();
    let draws = f64::from(rounds * 8 * 16);
    assert_eq!(
        kept.iter().map(|k| counts[k.0 as usize]).sum::<u32>(),
        draws as u32
    );
    let squares = kept.iter().map(|&(token, weight)| {
        let expected = draws * weight / total;
        (f64::from(counts[token as usize]) - expected).powi(2) / expected
    });
    let chi_square: f64 = squares.sum();
    println!("chi-square {chi_square:.2} of {draws} draws");
    // One in a thousand for seven degrees of freedom.
    assert!(chi_square < 24.32, "chi-square {chi_square}");
}

#[test]
fn penalties_change_the_rows_of_their_lanes_only() {
    let vocabulary = 1000;
    let lanes = [
        (
            2,
            Sampling {
                repetition: 1.3,
                ..Sampling::GREEDY
            },
        ),
        (1, WARM),
        (
            1,
            Sampling {
                presence: 0.7,
                frequency: -0.2,
                repetition: 0.5,
                ..WARM
            },
        ),
        (
            1,
            Sampling {
                frequency: 2.0,
                ..Sampling::GREEDY
            },
        ),
    ];
    let mut logits = gumbel(5, vocabulary, 3.0, 5);
    // The last lane's values saturate, and what cannot be chosen stays so.
    logits[4 * vocabulary..][..4].copy_from_slice(&[f32::MIN, NONE, f32::NAN, f32::MAX]);
    let bench = Bench::new(&logits, vocabulary, &lanes);
    // Tokens in neither, in the prompt, in the output and in both.
    let word = |i: usize| match i % 5 {
        0 | 1 => 0,
        2 => PENALTY_PROMPT,
        3 => i as u32 % 7 + 1,
        _ => PENALTY_PROMPT | (i as u32 % 3 + 1),
    };
    let mut words: Vec<u32> = (0..4 * vocabulary).map(word).collect();
    words[3 * vocabulary..][..4].copy_from_slice(&[1 << 30, 3, 3, 1]);
    bench.scratch.penalties.write(&words).unwrap();
    let tokens = bench.select(&[[0.5; UNIFORMS]; 4]);

    let got = bench.logits.read::<f32>().unwrap();
    let mut want = Vec::new();
    for (lane, &(rows, sampling)) in bench.lanes.iter().enumerate() {
        let words = &words[lane * vocabulary..][..vocabulary];
        for row in Bench::rows(rows) {
            want.extend(reference::penalize(
                &logits[row * vocabulary..][..vocabulary],
                words,
                &sampling,
            ));
        }
    }
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let free = 2 * vocabulary..3 * vocabulary;
    assert_eq!(bits(&got[free.clone()]), bits(&logits[free]));
    let special = 4 * vocabulary..4 * vocabulary + 4;
    assert_eq!(bits(&got[special.clone()]), bits(&want[special.clone()]));
    assert_eq!(got[special.start], f32::MIN);
    for rows in [0..2 * vocabulary, 3 * vocabulary..special.start] {
        assert_close("penalized", &got[rows.clone()], &want[rows], 1e-6, 1e-6);
    }
    let last = special.end..5 * vocabulary;
    assert_close("frequent", &got[last.clone()], &want[last], 1e-6, 1e-6);
    // The selection reads what the penalties left.
    assert_eq!(
        *tokens[0].as_ref().unwrap(),
        reference::argmax(&want[..vocabulary])
    );
}

#[test]
fn a_selection_past_its_scratch_is_refused() {
    let device = Device::new().unwrap();
    let scratch = SamplingScratch::new(&device, 64, 2, 20).unwrap();
    let logits = device.buffer_with(&[0f32; 64 * 20]).unwrap();
    let refused = |rows: &[[u32; 2]]| {
        let lanes: Vec<_> = rows
            .iter()
            .map(|&[first, rows]| (LaneRows { first, rows }, WARM))
            .collect();
        let mut graph = CommandGraph::new();
        select(&mut graph, &device, &logits, &lanes, &scratch).is_err()
    };
    assert!(!refused(&[[0, 16], [16, 4]]));
    assert!(refused(&[]) && refused(&[[0, 1]; 3]));
    assert!(refused(&[[0, 17]]) && refused(&[[0, 0]]) && refused(&[[18, 3]]));
}
