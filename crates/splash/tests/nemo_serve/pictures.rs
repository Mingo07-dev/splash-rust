//! Prompts with pictures on NemoChonk, on a server that LLMBar starts with a
//! projector and the draft. No engine here has answers to compare its own with,
//! so they are held against what the pictures show (`make_pictures.py`).

use std::time::{Duration, Instant};

use serde_json::json;

use super::becomes_ready;
use super::client::Served;
use super::seen::{Pictures, done, leaves};
use super::vision::{Oracle, list, text};

const CHAT: &str = "/v1/chat/completions";
/// What an answer must tell, each as one of the words between bars. Left out:
/// the pictures of which more than one thing is true.
const SHOWN: &[(&str, &[&str])] = &[
    ("tiny", &["red"]),
    (
        "exact",
        &["circle", "square", "triangle", "red", "blue", "green"],
    ),
    ("uneven", &["5|five"]),
    ("tie", &["left"]),
    ("wide", &["red", "yellow", "green", "blue", "black"]),
    ("tall", &["red", "yellow", "green", "blue", "black"]),
    ("nearly_full", &["4827"]),
    ("over", &["right"]),
    ("transparent", &["house|home"]),
    ("keyed", &["blue"]),
    ("grey", &["stripe|line|bar"]),
    ("palette", &["4|four"]),
    ("photo444", &["house"]),
    ("jpeg_grey", &["right"]),
    ("rotated", &["down"]),
    ("mirrored", &["63"]),
    ("webp", &["oval|ellipse"]),
    ("two", &["second"]),
    ("second_turn", &["5|five"]),
    ("second_turn_2", &["2|two"]),
    ("tool_picture", &["circle", "square", "triangle"]),
];
/// Wrong answers of these at most, set before the first run.
const WRONG: usize = 2;
/// For the next answer after a client left: more than the parts of a picture
/// that still run take, and less than the picture.
const FREED: Duration = Duration::from_secs(5);

pub fn are_seen(model: &str, draft: &str, projector: &str) {
    let pictures = Pictures {
        name: "nemochonk",
        oracle: Oracle::new("nemo", json!({})),
    };
    let mut served = Served::start("nemochonk", 131_072, model, Some(draft), Some(projector));
    becomes_ready(&served);
    let prompts = pictures.oracle.json("prompts.json");
    let mut wrong = Vec::new();
    for case in list(&prompts) {
        let name = text(&case["name"]);
        let start = Instant::now();
        let answer = served.post(CHAT, &pictures.oracle.request(case)).json();
        let time = start.elapsed().as_secs_f64();
        let told = text(&answer["choices"][0]["message"]["content"]);
        let [.., [input, cached, _]] = done(&served.lines())[..] else {
            panic!("no answer");
        };
        println!("{name}: {input} tokens, {cached} cached, {time:.1} s: {told}");
        assert_eq!(input as usize, list(&case["ids"]).len(), "{name}");
        assert!(!told.contains("[IMG"), "{told}");
        if name == "second_turn_2" {
            // The picture is not read again.
            let picture = &case["spans"][0];
            let end = [&picture["offset"], &picture["tokens"]].map(|it| it.as_u64().unwrap());
            assert!(u64::from(cached) >= end[0] + end[1], "{cached} cached");
        }
        let shown = SHOWN.iter().find(|(shown, _)| *shown == name);
        if shown.is_some_and(|(_, words)| !tells(told, words)) {
            wrong.push(name);
        }
    }
    assert!(wrong.len() <= WRONG, "{wrong:?}");

    leaves(&served, pictures.begin(&served, 2), FREED);
    pictures.ends_within_a_picture(&mut served);
    let lines = served.lines();
    println!("{} wrong {wrong:?}\n{}", wrong.len(), lines.join("\n"));
    pictures.llmbar_reads(&lines);
}

fn tells(answer: &str, words: &[&str]) -> bool {
    let answer = answer.to_lowercase();
    let told = |word: &&str| word.split('|').any(|word| answer.contains(word));
    words.iter().all(told)
}
