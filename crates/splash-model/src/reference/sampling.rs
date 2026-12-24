//! The penalties of a row of logits, the tokens its sampling keeps, and the
//! draw of one of them.

use crate::ops::{Drawn, PENALTY_COUNT, PENALTY_PROMPT};
use crate::sampling::Sampling;

/// Neither a NaN nor -inf, which no row selects.
fn selectable(logit: f32) -> bool {
    logit > f32::NEG_INFINITY
}

/// The logits after the penalties. A token's word tells whether the prompt
/// holds it and how often the output does.
pub fn penalize(logits: &[f32], words: &[u32], sampling: &Sampling) -> Vec<f32> {
    let penalized = |(&logit, &word): (&f32, &u32)| {
        if word == 0 || !selectable(logit) {
            return logit;
        }
        let repetition = f64::from(sampling.repetition);
        let mut value = match logit > 0.0 {
            true => f64::from(logit) / repetition,
            false => f64::from(logit) * repetition,
        };
        let count = word & PENALTY_COUNT;
        if count > 0 {
            let frequency = f64::from(sampling.frequency) * f64::from(count);
            value -= frequency + f64::from(sampling.presence);
        }
        value.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32
    };
    debug_assert_eq!(PENALTY_PROMPT & PENALTY_COUNT, 0);
    logits.iter().zip(words).map(penalized).collect()
}

/// The tokens a sampled row may draw, by their ids, and the weight of each:
/// the likeliest one's is 1. Of equal logits the lower id is the likelier.
pub fn distribution(logits: &[f32], sampling: &Sampling) -> Vec<(u32, f64)> {
    let ids = 0..logits.len() as u32;
    let mut order: Vec<u32> = ids.filter(|&t| selectable(logits[t as usize])).collect();
    // Stable, so equal logits keep the ids' order.
    order.sort_by(|&a, &b| logits[b as usize].partial_cmp(&logits[a as usize]).unwrap());
    let Some(&best) = order.first() else {
        return Vec::new();
    };
    let maximum = f64::from(logits[best as usize]);
    let below = |token: u32| f64::from(logits[token as usize]) - maximum;
    let temperature = f64::from(sampling.temperature);
    // Of a `min_p` of 0, -inf.
    let cut = temperature * f64::from(sampling.min_p).ln();
    let mut kept: Vec<(u32, f64)> = order
        .into_iter()
        .take_while(|&token| below(token) >= cut)
        .map(|token| (token, (below(token) / temperature).exp()))
        .collect();
    if sampling.top_k > 0 {
        kept.truncate(sampling.top_k as usize);
    }
    let mass: f64 = kept.iter().map(|k| k.1).sum();
    let target = f64::from(sampling.top_p) * mass;
    let mut before = 0.0;
    kept.retain(|&(_, weight)| {
        let keep = before <= target;
        before += weight;
        keep
    });
    kept.sort_unstable_by_key(|k| k.0);
    kept
}

/// The token whose share of the distribution, in the ids' order, holds
/// `uniform`; none of an empty one.
pub fn draw(distribution: &[(u32, f64)], uniform: f32) -> Option<u32> {
    let total: f64 = distribution.iter().map(|d| d.1).sum();
    let target = f64::from(uniform) * total;
    let mut sum = 0.0;
    let drawn = distribution.iter().find(|&&(_, weight)| {
        sum += weight;
        sum > target
    });
    drawn.or(distribution.last()).map(|d| d.0)
}

/// The token of a row that tests what a draft drew after it: that one if
/// `test` falls below its share of the distribution over the draft's, or one
/// that `uniform` draws from what the draft leaves of the distribution. So the
/// row's tokens follow the distribution, whatever the draft's shares.
pub fn test_drawn(
    distribution: &[(u32, f64)],
    drawn: &Drawn,
    test: f32,
    uniform: f32,
) -> Option<u32> {
    let total: f64 = distribution.iter().map(|d| d.1).sum();
    let share = |token: u32| {
        let kept = distribution.iter().find(|d| d.0 == token);
        kept.map_or(0.0, |d| d.1 / total)
    };
    let own = f64::from(drawn.shares[drawn.place]);
    if f64::from(test) * own < share(drawn.token()) {
        return Some(drawn.token());
    }
    let candidates = drawn.candidates.iter().zip(&drawn.shares);
    let left = candidates.map(|(&t, &q)| (t, (share(t) - f64::from(q)).max(0.0)));
    let others = distribution
        .iter()
        .filter(|d| !drawn.candidates.contains(&d.0))
        .map(|d| (d.0, d.1 / total));
    let left: Vec<(u32, f64)> = left.chain(others).filter(|d| d.1 > 0.0).collect();
    draw(&left, uniform)
}

#[cfg(test)]
mod tests {
    use super::*;

    const WARM: Sampling = Sampling {
        temperature: 1.0,
        ..Sampling::GREEDY
    };

    fn kept(logits: &[f32], sampling: Sampling) -> Vec<u32> {
        distribution(logits, &sampling)
            .iter()
            .map(|d| d.0)
            .collect()
    }

    #[test]
    fn a_penalty_depends_on_where_the_token_was() {
        let sampling = Sampling {
            repetition: 2.0,
            presence: 0.5,
            frequency: 0.25,
            ..Sampling::GREEDY
        };
        let words = [0, PENALTY_PROMPT, PENALTY_PROMPT, 3, 1];
        let logits = [4.0, 4.0, -4.0, 4.0, f32::NEG_INFINITY];
        let want = [4.0, 2.0, -8.0, 0.75, f32::NEG_INFINITY];
        assert_eq!(penalize(&logits, &words, &sampling), want);
        let huge = penalize(&[f32::MIN], &[1], &sampling);
        assert_eq!(huge, [f32::MIN]);
    }

    #[test]
    fn weights_fall_with_the_temperature() {
        let weights = distribution(
            &[0.0, 2.0, f32::NAN],
            &Sampling {
                temperature: 2.0,
                ..WARM
            },
        );
        assert_eq!(weights, [(0, (-1.0f64).exp()), (1, 1.0)]);
        assert_eq!(distribution(&[f32::NEG_INFINITY, f32::NAN], &WARM), []);
    }

    #[test]
    fn each_cut_reads_what_the_one_before_it_left() {
        // Weights 1, 1/2, 1/4, 1/8 and 1/8.
        let logits: Vec<f32> = [8.0f32, 2.0, 1.0, 4.0, 1.0].map(f32::ln).to_vec();
        assert_eq!(kept(&logits, Sampling { min_p: 0.2, ..WARM }), [0, 1, 3]);
        assert_eq!(kept(&logits, Sampling { top_k: 4, ..WARM }), [0, 1, 2, 3]);
        // A half of 2 is the first's own weight, and must be exceeded.
        assert_eq!(kept(&[0.0; 4], Sampling { top_p: 0.5, ..WARM }), [0, 1, 2]);
        let both = Sampling {
            top_k: 2,
            top_p: 0.6,
            ..WARM
        };
        assert_eq!(kept(&logits, both), [0]);
    }

    #[test]
    fn a_draw_falls_where_the_sum_passes_the_uniform() {
        let even: Vec<(u32, f64)> = [3, 5, 8, 9].map(|t| (t, 1.0)).to_vec();
        let drawn = [0.0, 0.24, 0.25, 0.74, 0.99].map(|u| draw(&even, u).unwrap());
        assert_eq!(drawn, [3, 3, 5, 8, 9]);
        assert_eq!(draw(&[], 0.5), None);
    }

    #[test]
    fn a_drawn_token_is_kept_by_its_share_or_replaced_from_the_rest() {
        // Shares of a half, a quarter and a quarter; the draft knows not 9.
        let kept = [(3, 2.0), (5, 1.0), (9, 1.0)];
        let mut drawn = Drawn {
            candidates: std::array::from_fn(|c| 100 + c as u32),
            shares: [0.0; 16],
            place: 0,
        };
        drawn.candidates[..3].copy_from_slice(&[5, 3, 7]);
        drawn.shares[..3].copy_from_slice(&[0.5, 0.25, 0.25]);
        let test = |place, test, uniform| {
            let drawn = Drawn { place, ..drawn };
            test_drawn(&kept, &drawn, test, uniform)
        };
        // The draft draws 5 twice as often as it comes, and 3 half as often.
        assert_eq!(test(0, 0.49, 0.9), Some(5));
        assert_eq!(test(1, 0.99, 0.9), Some(3));
        // What it leaves: a quarter of 3 and all of 9.
        assert_eq!([0.49, 0.51].map(|u| test(0, 0.5, u)), [Some(3), Some(9)]);
        assert_eq!(test(2, 0.0, 0.1), Some(3));
    }
}
