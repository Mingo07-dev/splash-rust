//! The sequence that answers the server's jobs.

use splash_engine::decode::Sequence;
use splash_model::{ModelError, sampling};
use splash_server::Sampling;

use super::worker::Decoder;
use crate::load::random_seed;

impl Decoder for Sequence<'_> {
    type Error = ModelError;

    fn restart(&mut self, sampling: Sampling) -> Result<(), ModelError> {
        let seed = sampling.seed.unwrap_or_else(random_seed);
        let sampling = of_the_model(sampling);
        Sequence::restart(self, sampling, seed)?;
        if !draft_takes(&sampling) {
            self.set_draft_aside();
        }
        Ok(())
    }

    fn feed(
        &mut self,
        tokens: &[u32],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<u32>, ModelError> {
        self.feed_unless(tokens, cancelled)
    }
}

/// Whether a draft can guess for this sampling. For now only where the
/// likeliest token is taken as it is; once [`Sequence::feed`] draws with a
/// draft too, this goes.
fn draft_takes(sampling: &sampling::Sampling) -> bool {
    !sampling.samples() && !sampling.penalizes()
}

/// The server has checked the values already.
fn of_the_model(asked: Sampling) -> sampling::Sampling {
    sampling::Sampling {
        temperature: asked.temperature,
        top_p: asked.top_p,
        top_k: asked.top_k,
        min_p: asked.min_p,
        repetition: asked.repetition_penalty,
        presence: asked.presence_penalty,
        frequency: asked.frequency_penalty,
    }
}

#[cfg(test)]
mod tests {
    use splash_model::qwen4::dimensions::DEFAULT_SAMPLING;
    use splash_model::sampling::Sampling as Model;

    use super::*;

    #[test]
    fn each_value_keeps_its_meaning() {
        let asked = Sampling {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 40,
            min_p: 0.05,
            repetition_penalty: 1.1,
            presence_penalty: 0.5,
            frequency_penalty: -0.25,
            seed: Some(7),
        };
        let want = Model {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 40,
            min_p: 0.05,
            repetition: 1.1,
            presence: 0.5,
            frequency: -0.25,
        };
        assert_eq!(of_the_model(asked), want);
    }

    #[test]
    fn a_draft_guesses_only_the_likeliest_token() {
        let greedy = Model {
            temperature: 0.0,
            ..DEFAULT_SAMPLING
        };
        assert!(draft_takes(&greedy));
        let refused = [
            DEFAULT_SAMPLING,
            Model {
                repetition: 1.1,
                ..greedy
            },
            Model {
                presence: 0.5,
                ..greedy
            },
            Model {
                frequency: 0.5,
                ..greedy
            },
        ];
        for sampling in refused {
            assert!(!draft_takes(&sampling), "{sampling:?}");
        }
    }
}
