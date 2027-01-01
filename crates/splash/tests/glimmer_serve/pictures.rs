//! Prompts with pictures, on a server that LLMBar starts with a projector:
//! splash-m1's answers to the vision oracle, and what a picture costs those who
//! wait while it is encoded.

use serde_json::json;

use super::client::Served;
use super::seen::{Pictures, leaves};
use super::splash_m1::{Answers, tokenizer};
use super::vision::Oracle;
use super::{FREED, becomes_ready, completes_as_splash_m1, oracle, reasons_as_asked};

/// As `glimmer_pictures` of `splash-engine` says.
const NEAR_TIES: &[(&str, usize, f32)] = &[
    ("photo420", 7, 0.113),
    ("photo444", 0, 0.072),
    ("mirrored", 3, 0.093),
    ("webp", 36, 0.063),
    // In the message that the model writes to itself before the text.
    ("tool_picture", 29, 0.006),
];

pub fn answers_as_splash_m1(model: &str, draft: &str, projector: &str) {
    let pictures = Pictures {
        name: "glimmer",
        oracle: Oracle::new("glimmer", json!({"current_date": "2026-12-27"})),
    };
    let mut served = Served::start("glimmer", 131_072, model, Some(draft), Some(projector));
    becomes_ready(&served);
    let answers = Answers {
        oracle: &pictures.oracle,
        tokenizer: tokenizer(model),
        near_ties: NEAR_TIES,
    };
    let others = answers.not_given_by(&served);
    assert!(others.is_empty(), "not splash-m1's: {others:?}");
    let streams = serde_json::from_slice(&oracle("decode/streams.json")).expect("JSON");
    completes_as_splash_m1(&served, &streams, "chat_sql_joins");
    reasons_as_asked(&served);

    leaves(&served, pictures.begin(&served, 2), FREED);
    pictures.ends_within_a_picture(&mut served);
    let lines = served.lines();
    println!("{}", lines.join("\n"));
    pictures.llmbar_reads(&lines);
}
