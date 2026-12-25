//! The selection of tokens from constructed logits, which need no model,
//! against the CPU reference.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::ops::Range;

use common::{assert_close, sample};
use splash_metal::{Buffer, CommandGraph, Device};
use splash_model::ops::{
    Drawn, Guesses, LaneRows, PENALTY_PROMPT, SamplingScratch, Tree, path_rows, select, verify,
};
use splash_model::qwen4::dimensions::QWEN4_35B;
use splash_model::reference::{self, distribution, draw, test_drawn};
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
        self.verify(uniforms, &[])
    }

    /// The same of rows that follow each lane's `guesses`.
    fn verify(&self, uniforms: &[[f32; UNIFORMS]], guesses: &[Guesses]) -> Vec<Result<u32>> {
        self.scratch
            .uniforms
            .write(uniforms.as_flattened())
            .unwrap();
        let mut graph = CommandGraph::new();
        let (device, logits) = (&self.device, &self.logits);
        let (lanes, scratch) = (&self.lanes, &self.scratch);
        verify(&mut graph, device, logits, lanes, guesses, scratch).unwrap();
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
    let uniforms = std::iter::repeat_with(|| random.cycle().0).flatten();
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
        let mut uniforms: Vec<_> = randoms.iter_mut().map(|r| r.cycle().0).collect();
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
        let uniforms: Vec<_> = randoms.iter_mut().map(|r| r.cycle().0).collect();
        for token in bench.select(&uniforms) {
            counts[token.unwrap() as usize] += 1;
        }
    }
    let draws = f64::from(rounds * 8 * 16);
    let chi_square = chi_square(&distribution(&row, &sampling), &counts, draws);
    println!("chi-square {chi_square:.2} of {draws} draws");
    // One in a thousand for seven degrees of freedom.
    assert!(chi_square < 24.32, "chi-square {chi_square}");
}

/// A draft's idea of `row`: its 16 best tokens under some noise, in an order of
/// their own, and the one that `uniform` draws of them.
fn guess(row: &[f32], noise: &[f32], uniform: f32) -> Drawn {
    let noisy: Vec<f32> = row.iter().zip(noise).map(|(l, n)| l + n).collect();
    let mut order: Vec<u32> = (0..row.len() as u32).collect();
    order.select_nth_unstable_by(16, |&a, &b| {
        noisy[b as usize].partial_cmp(&noisy[a as usize]).unwrap()
    });
    let candidates: [u32; 16] = order[..16].try_into().unwrap();
    let weights = candidates.map(|t| noisy[t as usize].exp());
    let total: f32 = weights.iter().sum();
    let shares = weights.map(|w| w / total);
    let numbered: Vec<_> = (0..16).zip(shares.map(f64::from)).collect();
    Drawn {
        candidates,
        shares,
        place: draw(&numbered, uniform).unwrap() as usize,
    }
}

#[test]
fn rows_test_what_a_draft_drew_after_them() {
    let own = Sampling {
        top_p: 0.95,
        top_k: 20,
        ..WARM
    };
    let cold = Sampling {
        temperature: 0.6,
        ..own
    };
    // The last lane's row after its last guess tests nothing.
    let lanes = [(7, own), (1, WARM), (4, Sampling::GREEDY), (8, cold)];
    let logits = gumbel(20, VOCABULARY, 1.5, 21);
    let bench = Bench::new(&logits, VOCABULARY, &lanes);
    let row = |r: usize| &logits[r * VOCABULARY..][..VOCABULARY];
    let noise = gumbel(1, VOCABULARY + 1000, 1.0, 22);
    let mut random = Random::new(23);
    let (mut kept, mut replaced, mut moved) = (0, 0, 0);
    for round in 0..12 {
        let uniforms: Vec<_> = (0..4).map(|_| random.cycle().0).collect();
        let draws = random.cycle().0;
        let drawn = |r: usize| guess(row(r), &noise[(r + 20 * round) % 1000..], draws[r]);
        let rows = |lane: usize| Bench::rows(bench.lanes[lane].0);
        let drawn: Vec<Vec<Drawn>> = (0..4)
            .map(|lane| rows(lane).take(7).map(drawn).collect())
            .collect();
        let tokens = [0; 8];
        let trees = lanes.each_ref().map(|lane| Tree::chain(lane.0).unwrap());
        let guesses: Vec<_> = trees
            .iter()
            .zip(&drawn)
            .map(|(tree, drawn)| Guesses {
                tokens: &tokens[..tree.rows() as usize],
                tree,
                drawn,
            })
            .collect();
        let got = bench.verify(&uniforms, &guesses);
        for (lane, &(_, sampling)) in lanes.iter().enumerate() {
            for (i, r) in rows(lane).enumerate() {
                let token = *got[r].as_ref().unwrap();
                if !sampling.samples() {
                    assert_eq!(token, reference::argmax(row(r)));
                    continue;
                }
                let kept_tokens = distribution(row(r), &sampling);
                let (uniform, test) = (uniforms[lane][i], uniforms[lane][16 + 4 * i]);
                let want = |test, uniform| match drawn[lane].get(i) {
                    Some(drawn) => test_drawn(&kept_tokens, drawn, test, uniform),
                    None => draw(&kept_tokens, uniform),
                };
                if Some(token) != want(test, uniform) {
                    moved += 1;
                    let shifts = [-MARGIN, 0.0, MARGIN];
                    let near = shifts.map(|t| shifts.map(|u| want(test + t, uniform + u)));
                    let near = near.as_flattened();
                    assert!(
                        near.contains(&Some(token)),
                        "lane {lane}, row {r}: {token} of {near:?}"
                    );
                }
                match drawn[lane].get(i).map(Drawn::token) == Some(token) {
                    true => kept += 1,
                    false => replaced += 1,
                }
            }
        }
    }
    println!("{kept} kept, {replaced} replaced, {moved} at a boundary");
    assert!(kept > 50 && replaced > 50 && moved < 10);
}

#[test]
fn a_draft_leaves_the_distribution_as_it_is() {
    let vocabulary = 512;
    // The draft knows six of the target's eight tokens, and ten it never takes.
    let tokens = [0, 31, 32, 255, 256, 400, 510, 511];
    let mut row = vec![NONE; vocabulary];
    for (i, token) in tokens.into_iter().enumerate() {
        row[token] = i as f32 * 0.3;
    }
    let candidates = std::array::from_fn(|c| match c {
        0..6 => tokens[c + 2] as u32,
        _ => 100 + c as u32,
    });
    let weights: [f32; 16] = std::array::from_fn(|c| ((c * 7 % 16) as f32 * -0.4).exp());
    let total: f32 = weights.iter().sum();
    let shares = weights.map(|w| w / total);
    let numbered: Vec<_> = (0..16).zip(shares.map(f64::from)).collect();
    let bench = Bench::new(&row.repeat(8 * 7), vocabulary, &[(7, WARM); 8]);
    let mut randoms: Vec<_> = (0..8).map(|lane| Random::new(77 + lane)).collect();
    let mut draws = Random::new(5);
    let (rounds, mut counts, mut kept) = (120, vec![0u32; vocabulary], 0);
    for _ in 0..rounds {
        let uniforms: Vec<_> = randoms.iter_mut().map(|r| r.cycle().0).collect();
        let draws = draws.cycle().0;
        let drawn: Vec<Drawn> = draws[..56]
            .iter()
            .map(|&uniform| Drawn {
                candidates,
                shares,
                place: draw(&numbered, uniform).unwrap() as usize,
            })
            .collect();
        let tree = Tree::chain(7).unwrap();
        let guesses: Vec<_> = drawn
            .chunks(7)
            .map(|drawn| Guesses {
                tokens: &[0; 7],
                tree: &tree,
                drawn,
            })
            .collect();
        for (token, drawn) in bench.verify(&uniforms, &guesses).into_iter().zip(&drawn) {
            let token = token.unwrap();
            counts[token as usize] += 1;
            kept += u32::from(token == drawn.token());
        }
    }
    let draws = f64::from(rounds * 8 * 7);
    let chi_square = chi_square(&distribution(&row, &WARM), &counts, draws);
    println!("chi-square {chi_square:.2} of {draws} draws, {kept} of the draft's");
    assert!(f64::from(kept) > 0.1 * draws);
    // One in a thousand for seven degrees of freedom.
    assert!(chi_square < 24.32, "chi-square {chi_square}");
}

/// How far the counts of `draws` tokens are from what `kept` gives.
fn chi_square(kept: &[(u32, f64)], counts: &[u32], draws: f64) -> f64 {
    let total: f64 = kept.iter().map(|k| k.1).sum();
    let counted = |k: &(u32, f64)| counts[k.0 as usize];
    assert_eq!(kept.iter().map(counted).sum::<u32>(), draws as u32);
    let squares = kept.iter().map(|&(token, weight)| {
        let expected = draws * weight / total;
        (f64::from(counts[token as usize]) - expected).powi(2) / expected
    });
    squares.sum()
}

#[test]
fn penalties_count_the_guesses_before_a_row() {
    let vocabulary = 600;
    let penalized = Sampling {
        repetition: 1.2,
        presence: 0.4,
        frequency: 0.3,
        ..Sampling::GREEDY
    };
    let logits = gumbel(6, vocabulary, 3.0, 8);
    let bench = Bench::new(&logits, vocabulary, &[(2, penalized), (4, penalized)]);
    let mut words = vec![0u32; 2 * vocabulary];
    words[vocabulary + 5] = PENALTY_PROMPT | 1;
    words[vocabulary + 7] = 2;
    bench.scratch.penalties.write(&words).unwrap();
    // The first token of a lane is in its words already.
    let tokens: [&[u32]; 2] = [&[7, 9], &[7, 5, 11, 5]];
    let trees = [&[0][..], &[0, 0, 2]].map(|parents| Tree::after(parents).unwrap());
    let guesses = [0, 1].map(|lane| Guesses {
        tokens: tokens[lane],
        tree: &trees[lane],
        drawn: &[],
    });
    bench.verify(&[[0.0; UNIFORMS]; 2], &guesses);
    let got = bench.logits.read::<f32>().unwrap();
    for (lane, tokens) in tokens.iter().enumerate() {
        for (i, row) in Bench::rows(bench.lanes[lane].0).enumerate() {
            let mut words = words[lane * vocabulary..][..vocabulary].to_vec();
            let before = path_rows(trees[lane].path(i as u32)).skip(1);
            before.for_each(|r| words[tokens[r as usize] as usize] += 1);
            let cells = row * vocabulary..(row + 1) * vocabulary;
            let want = reference::penalize(&logits[cells.clone()], &words, &penalized);
            assert_close("penalized", &got[cells], &want, 1e-6, 1e-6);
        }
    }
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
    // Guesses as many as the rows, and draws no more than a draft makes.
    let refused = |rows: u32, tokens: usize, tree: &Tree, drawn: usize| {
        let lanes = [(LaneRows { first: 0, rows }, WARM)];
        let drawn = vec![guess(&[0.0; 64], &[0.0; 64], 0.5); drawn];
        let guesses = [Guesses {
            tokens: &vec![0; tokens],
            tree,
            drawn: &drawn,
        }];
        let mut graph = CommandGraph::new();
        verify(&mut graph, &device, &logits, &lanes, &guesses, &scratch).is_err()
    };
    let chain = |rows| Tree::chain(rows).unwrap();
    assert!(!refused(8, 8, &chain(8), 7) && !refused(3, 3, &chain(3), 3));
    assert!(refused(8, 7, &chain(8), 7) && refused(8, 8, &chain(7), 7));
    assert!(refused(8, 8, &chain(8), 8) && refused(2, 2, &chain(2), 3));
    // Draws only follow a chain.
    let tree = Tree::after(&[0, 0]).unwrap();
    assert!(!refused(3, 3, &tree, 0) && refused(3, 3, &tree, 1));
}
