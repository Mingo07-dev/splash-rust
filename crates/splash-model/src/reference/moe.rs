//! The mixture of experts of one row.

use super::{project, sigmoid};
use crate::float::bf16_round;

/// The `top` best of a row's scores (the lowest expert first on a tie) with
/// their softmax among themselves, then the shared expert, numbered after the
/// others, with its gate's sigmoid.
pub fn moe_routes(scores: &[f32], shared_logit: f32, top: usize) -> Vec<(u32, f32)> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    order.truncate(top);
    let share = |expert: usize| f64::from(scores[expert] - scores[order[0]]).exp();
    let total: f64 = order.iter().map(|&e| share(e)).sum();
    let mut routes: Vec<_> = order
        .iter()
        .map(|&e| (e as u32, (share(e) / total) as f32))
        .collect();
    routes.push((scores.len() as u32, sigmoid(shared_logit)));
    routes
}

/// An expert's weights, row-major.
#[derive(Clone, Debug)]
pub struct Expert {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

impl Expert {
    /// `down(up(x) * silu(gate(x)))`, bf16.
    pub fn output(&self, input: &[f32]) -> Vec<f32> {
        let through = |input: &[f32], weights: &[f32]| -> Vec<f32> {
            let sums = project(input, weights, input.len());
            sums.into_iter().map(|(sum, _)| bf16_round(sum)).collect()
        };
        let gate = through(input, &self.gate).into_iter();
        let activated = gate
            .zip(through(input, &self.up))
            .map(|(g, u)| bf16_round(u * g * sigmoid(g)));
        through(&activated.collect::<Vec<_>>(), &self.down)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_fall_by_score_and_share_a_softmax() {
        let two = 2f32.ln();
        let routes = moe_routes(&[0.0, two, -5.0, two], 0.0, 3);
        let ids: Vec<u32> = routes.iter().map(|r| r.0).collect();
        assert_eq!(ids, [1, 3, 0, 4]);
        for (route, want) in routes.iter().zip([0.4, 0.4, 0.2, 0.5]) {
            assert!((route.1 - want).abs() < 1e-6, "{route:?}");
        }
    }

    #[test]
    fn a_closed_gate_silences_its_expert() {
        let expert = |gate| Expert {
            gate: vec![gate, 0.0],
            up: vec![1.0, 1.0],
            down: vec![1.0, -2.0],
        };
        assert_eq!(expert(0.0).output(&[1.0, 3.0]), [0.0, 0.0]);
        // silu(64) is 64.
        assert_eq!(expert(64.0).output(&[1.0, 3.0]), [256.0, -512.0]);
    }
}
