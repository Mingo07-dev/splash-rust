//! The finish of a head's logits.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/ops/LogitFinish.cpp (Apache-2.0; see NOTICE). Changes: always both the cap and
//! the bound.

use splash_metal::{Buffer, CommandGraph, PipelineKey, Size3};

use super::{GROUP_THREADS, dispatch};

/// What a model does to its head's logits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogitFinish {
    /// Logits of a row.
    pub vocabulary: u32,
    /// Those of real tokens, the first ones: the rest are never drawn.
    pub tokens: u32,
    /// `softcap * tanh(logit / softcap)`.
    pub softcap: f32,
}

/// `LogitFinishParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    rows: u32,
    vocabulary: u32,
    tokens: u32,
    softcap: f32,
}

/// Finishes `rows` rows of fp32 logits in place.
pub fn finish_logits(graph: &mut CommandGraph, logits: &Buffer, rows: u32, finish: LogitFinish) {
    graph.push(dispatch(
        PipelineKey::new("logit_finish"),
        vec![logits.clone()],
        &Params {
            rows,
            vocabulary: finish.vocabulary,
            tokens: finish.tokens,
            softcap: finish.softcap,
        },
        Size3::new(finish.vocabulary.div_ceil(GROUP_THREADS), rows, 1),
        GROUP_THREADS,
    ));
}
