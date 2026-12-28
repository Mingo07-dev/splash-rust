//! What sets one model family's chats apart from another's.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! install/families.py (Apache-2.0; see NOTICE).

use crate::engine::Sampling;

const QWEN4_SAMPLING: Sampling = Sampling {
    temperature: 1.0,
    top_p: 0.95,
    top_k: 20,
    min_p: 0.0,
    repetition_penalty: 1.0,
    presence_penalty: 0.0,
    frequency_penalty: 0.0,
    seed: None,
};
const GLIMMER_SAMPLING: Sampling = Sampling {
    top_k: 64,
    ..QWEN4_SAMPLING
};

/// The family a model's chat template and answers are of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatFormat {
    Qwen4,
    /// Muse Glimmer's.
    Glimmer,
}

impl ChatFormat {
    /// How tokens are drawn when a request does not say.
    pub fn default_sampling(self) -> Sampling {
        match self {
            Self::Qwen4 => QWEN4_SAMPLING,
            Self::Glimmer => GLIMMER_SAMPLING,
        }
    }
}
