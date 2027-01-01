//! Prompts with pictures on M6, on a server that LLMBar starts with a projector:
//! splash-m1's answers to the vision oracle, and what a picture costs those who
//! wait while it is encoded.

use std::time::Duration;

use serde_json::json;

use super::client::Served;
use super::seen::{Pictures, leaves};
use super::splash_m1::{Answers, tokenizer};
use super::vision::Oracle;
use super::{becomes_ready, calls_a_tool};

/// As `m6_pictures` of `splash-engine` says.
const NEAR_TIES: &[(&str, usize, f32)] = &[
    ("exact", 35, 0.089),
    ("jpeg_grey", 31, 0.012),
    ("webp", 52, 0.069),
];
/// The answers that leave splash-m1's at no near tie: `PARTED` of `m6_pictures`,
/// which says why.
const PARTED: [&str; 11] = [
    "tie",
    "nearly_full",
    "over",
    "transparent",
    "grey",
    "grey16",
    "palette",
    "photo420",
    "mirrored",
    "two",
    "tool_picture",
];
/// For the next answer after a client left: more than the parts of a picture
/// that still run take, and less than the picture.
const FREED: Duration = Duration::from_secs(5);

pub fn answers_as_splash_m1(model: &str, draft: &str, projector: &str) {
    let pictures = Pictures {
        name: "m6",
        oracle: Oracle::new("qwen4", json!({})),
    };
    let mut served = Served::start("m6", 131_072, model, Some(draft), Some(projector));
    becomes_ready(&served);
    let answers = Answers {
        oracle: &pictures.oracle,
        tokenizer: tokenizer(model),
        near_ties: NEAR_TIES,
    };
    let others = answers.not_given_by(&served);
    calls_a_tool(&served);

    leaves(&served, pictures.begin(&served, 2), FREED);
    pictures.ends_within_a_picture(&mut served);
    let lines = served.lines();
    println!("{}", lines.join("\n"));
    pictures.llmbar_reads(&lines);
    // Last, so that it hides none of the checks above.
    assert_eq!(others, PARTED, "not splash-m1's");
}
