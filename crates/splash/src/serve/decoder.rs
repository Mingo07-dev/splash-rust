//! The sequence that answers the server's jobs.

use std::ops::ControlFlow;

use splash_engine::decode::{Sequence, generate};
use splash_engine::picture::Picture;
use splash_model::target::TargetModel;
use splash_model::vision::{PatchGrid, VisionTower};
use splash_model::{ModelError, sampling};
use splash_server::Sampling;

use super::worker::Decoder;
use crate::load::random_seed;

/// Tokens read, and then written, before the server is ready.
const WARM_UP: u32 = 64;
/// Patches of the picture then seen, each way.
const WARM_UP_PATCHES: u32 = 4;

impl<M: TargetModel> Decoder for Sequence<'_, M> {
    type Error = ModelError;

    const STOP_TOKENS: &'static [u32] = M::STOP_TOKENS;

    fn forget(&mut self) {
        self.forget_prompt();
    }

    fn resume(
        &mut self,
        prompt: &[u32],
        pictures: Vec<splash_server::Picture>,
        sampling: Sampling,
    ) -> Result<usize, ModelError> {
        let seed = sampling.seed.unwrap_or_else(random_seed);
        let pictures = pictures.into_iter().map(of_the_engine);
        let pictures = pictures.collect::<Result<_, _>>()?;
        self.resume_with_pictures(prompt, pictures, of_the_model(sampling), seed)
    }

    fn feed(
        &mut self,
        tokens: &[u32],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<u32>, ModelError> {
        self.feed_unless(tokens, cancelled)
    }
}

/// Has the GPU take in the weights and build its programs, which would else
/// keep the first client waiting for seconds: those of its pictures too, if it
/// has a `tower` to see any.
pub fn warm_up<M: TargetModel>(
    sequence: &mut Sequence<'_, M>,
    tower: Option<&VisionTower>,
) -> Result<(), ModelError> {
    let prompt: Vec<u32> = (0..WARM_UP).collect();
    let pictures = tower.map(black).transpose()?.into_iter().collect();
    sequence.resume_with_pictures(&prompt, pictures, sampling::Sampling::GREEDY, 0)?;
    let feed = |tokens: &[u32]| sequence.feed(tokens);
    generate(&prompt, WARM_UP as usize, &[], feed, |_| {
        ControlFlow::Continue(())
    })?;
    Ok(())
}

/// A small picture for the first tokens of a prompt.
fn black(tower: &VisionTower) -> Result<Picture, ModelError> {
    let grid = tower.grid(WARM_UP_PATCHES, WARM_UP_PATCHES)?;
    Ok(Picture {
        offset: 0,
        grid,
        digest: [0; 16],
        pixels: vec![0; tower.pixel_bytes(grid)],
    })
}

fn of_the_engine(picture: splash_server::Picture) -> Result<Picture, ModelError> {
    let image = picture.image;
    let grid = PatchGrid::new(image.grid.height, image.grid.width)?;
    Ok(Picture {
        offset: picture.offset,
        grid: if image.grid.breaks {
            grid.with_breaks()
        } else {
            grid
        },
        digest: image.digest,
        pixels: image.pixels,
    })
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
    use splash_model::glimmer::graph::Model as Glimmer;
    use splash_model::nemochonk::graph::Model as NemoChonk;
    use splash_model::qwen4::graph::Model as Qwen4;
    use splash_model::sampling::Sampling as Model;
    use splash_server::ChatFormat;

    use super::*;

    #[test]
    fn a_client_that_says_nothing_gets_the_models_own_sampling() {
        let served = |format: ChatFormat| of_the_model(format.default_sampling());
        assert_eq!(served(ChatFormat::Qwen4), Qwen4::DEFAULT_SAMPLING);
        assert_eq!(served(ChatFormat::Glimmer), Glimmer::DEFAULT_SAMPLING);
        assert_eq!(served(ChatFormat::NemoChonk), NemoChonk::DEFAULT_SAMPLING);
    }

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
}
