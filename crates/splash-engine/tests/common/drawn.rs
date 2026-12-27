//! Tokens drawn with a draft: the same for the same seed.

use splash_engine::decode::Sequence;
use splash_metal::Device;
use splash_model::draft::Draft;
use splash_model::sampling::Sampling;
use splash_model::target::TargetModel;

use super::{Run, Text, mean, run};

/// The likeliest token once those before it count.
const PENALIZED: Sampling = Sampling {
    repetition: 1.1,
    frequency: 0.2,
    ..Sampling::GREEDY
};

/// Decodes `count` tokens after each of `texts` by the model's default sampling
/// with the draft, and prints how fast. Some are drawn again, and some chosen
/// with penalties, with the draft and without.
pub fn check_drawn<M: TargetModel>(
    device: &Device,
    model: &M,
    draft: &Draft,
    texts: &[Text],
    count: usize,
) {
    let run = |text: &Text, sampling, drafted| {
        let room = (text.prompt.len() + count) as u32;
        let sequence = Sequence::new(device, model, room).unwrap();
        let sequence = sequence.with_sampling(sampling, 1).unwrap();
        let sequence = match drafted {
            true => sequence.with_draft(draft).unwrap(),
            false => sequence,
        };
        run(sequence, &text.prompt, count)
    };
    let drawn = |text: &Text| run(text, M::DEFAULT_SAMPLING, true);
    let runs: Vec<Run> = texts.iter().map(drawn).collect();
    for (text, run) in texts.iter().zip(&runs) {
        let (speed, a_step) = (run.speed, run.a_step);
        println!(
            "{} drawn: {speed:.1} tokens/s, {a_step:.2} a step",
            text.name
        );
    }
    println!("mean of the drawn: {}", mean(&runs));
    for (text, run) in texts.iter().zip(&runs).step_by(7) {
        assert_eq!(drawn(text).tokens, run.tokens, "{} drawn again", text.name);
    }
    for text in texts.iter().step_by(7) {
        let [plain, drafted] = [false, true].map(|draft| run(text, PENALIZED, draft));
        assert_eq!(drafted.tokens, plain.tokens, "{} with penalties", text.name);
    }
}
