//! NemoChonk's mixture of experts of one row.

use super::{clamped_square, project, sigmoid};
use crate::float::bf16_round;

/// The `top` experts of the highest `sigmoid(score) + bias` (the lowest first
/// on a tie), each weighed by its sigmoid alone, over their sum, by `scale`.
pub fn biased_routes(scores: &[f32], bias: &[f32], top: usize, scale: f32) -> Vec<(u32, f32)> {
    let ranks: Vec<f32> = scores
        .iter()
        .zip(bias)
        .map(|(s, b)| sigmoid(*s) + b)
        .collect();
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| ranks[b].total_cmp(&ranks[a]));
    order.truncate(top);
    let total: f32 = order.iter().map(|&e| sigmoid(scores[e])).sum();
    let weight = |e: usize| sigmoid(scores[e]) / total * scale;
    order.into_iter().map(|e| (e as u32, weight(e))).collect()
}

/// The weights, row-major, of an expert without a gate.
#[derive(Clone, Debug)]
pub struct UngatedExpert {
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

impl UngatedExpert {
    /// `down(clamped_square(up(x)))`, bf16.
    pub fn output(&self, input: &[f32]) -> Vec<f32> {
        let up = project(input, &self.up, input.len()).into_iter();
        let squares: Vec<f32> = up.map(|(sum, _)| clamped_square(sum)).collect();
        let down = project(&squares, &self.down, squares.len()).into_iter();
        down.map(|(sum, _)| bf16_round(sum)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bias_ranks_an_expert_but_does_not_weigh_it() {
        let routes = biased_routes(&[0.0, 0.0, 9.0, 0.0], &[0.0, 0.7, 0.0, 0.7], 3, 2.0);
        let ids: Vec<u32> = routes.iter().map(|r| r.0).collect();
        assert_eq!(ids, [1, 3, 2]);
        assert_eq!(routes[0].1, routes[1].1);
        assert!((routes.iter().map(|r| r.1).sum::<f32>() - 2.0).abs() < 1e-6);
    }

    #[test]
    fn an_expert_squares_its_positive_part() {
        let expert = UngatedExpert {
            up: vec![1.0, 0.0, 0.0, 1.0],
            down: vec![1.0, 5.0],
        };
        assert_eq!(expert.output(&[1e6, -2.0]), [256.0]);
    }
}
