//! The front type, from tokens to deltas.

use serde_json::json;

use super::*;
use crate::output::decode::{Piece, Tag};
use crate::output::{End, Finished, Format, Opening, Output};

/// The tokens of `text`: each tag one token, the rest `size` bytes a token.
pub(super) fn tokens(text: &str, size: usize) -> Vec<Piece<'_>> {
    let mut pieces = Vec::new();
    let mut rest = text.as_bytes();
    while !rest.is_empty() {
        let tag_at = |bytes: &[u8]| {
            let starts = |tag: &Tag| bytes.starts_with(tag.text().as_bytes());
            Tag::ALL.into_iter().find(starts)
        };
        if let Some(tag) = tag_at(rest) {
            pieces.push(Piece::Tag(tag));
            rest = &rest[tag.text().len()..];
            continue;
        }
        let mut end = 1;
        while end < size.min(rest.len()) && tag_at(&rest[end..]).is_none() {
            end += 1;
        }
        pieces.push(Piece::Bytes(&rest[..end]));
        rest = &rest[end..];
    }
    pieces
}

/// The deltas of an output of `pieces`, and how it ended.
pub(super) fn run(
    pieces: &[Piece<'_>],
    format: Format,
    mode: Mode,
    stops: &[&str],
    end: End,
) -> (Read, Finished) {
    let stops = stops.iter().map(|&stop| stop.to_owned()).collect();
    let mut output = Output::new(format, mode, stops);
    let mut deltas = Vec::new();
    for &piece in pieces {
        deltas.extend(output.push(piece));
    }
    let finished = output.finish(end);
    deltas.extend(finished.deltas.iter().cloned());
    (Read::of(&deltas), finished)
}

fn chat(thinking: bool, tools: Vec<Tool>) -> Format {
    let opening = if thinking {
        Opening::Reasoning
    } else {
        Opening::Answer
    };
    Format::Chat { opening, tools }
}

#[test]
fn reasoning_content_and_calls_from_tokens() {
    let text = format!(
        "Let me see 🌍.\n</think>\n\nSure.{}",
        call("weather", &[("city", "Zürich")])
    );
    for size in [1, 2, 5, 100] {
        let (read, finished) = run(
            &tokens(&text, size),
            chat(true, weather()),
            Mode::Streamed,
            &[],
            End::Stop,
        );
        assert_eq!(read.reasoning, "Let me see 🌍.\n");
        assert_eq!(read.content, "Sure.");
        assert_eq!(read.objects(), [("weather", json!({"city": "Zürich"}))]);
        assert!(finished.called && !finished.cut && !finished.stopped);
    }
}

#[test]
fn a_text_completion_is_its_text() {
    let text = format!("a</think>\n{}é", call("weather", &[]));
    let (read, finished) = run(
        &tokens(&text, 1),
        Format::Text,
        Mode::Complete,
        &[],
        End::Length,
    );
    assert_eq!(read.content, text);
    assert!(!finished.called && !finished.cut);
}

#[test]
fn spelled_tags_are_text_in_every_part() {
    let text = "why </think> still\n";
    let pieces = [
        Piece::Bytes(text.as_bytes()),
        Piece::Tag(Tag::ThinkEnd),
        Piece::Bytes(b"<tool_call>\n<function=weather>\n</function>"),
    ];
    let (read, _) = run(
        &pieces,
        chat(true, weather()),
        Mode::Complete,
        &[],
        End::Stop,
    );
    assert_eq!(read.reasoning, text);
    assert_eq!(read.content, "<tool_call>\n<function=weather>\n</function>");
    assert!(read.calls.is_empty());
}

#[test]
fn an_unfinished_character_ends_nothing() {
    let (read, _) = run(
        &[Piece::Bytes(b"ok\xe2\x82")],
        Format::Text,
        Mode::Complete,
        &[],
        End::Length,
    );
    assert_eq!(read.content, "ok");
}

#[test]
fn a_length_limit_calls_nothing_made() {
    let text = call("weather", &[("city", "Paris")]);
    let (read, finished) = run(
        &tokens(&text, 3),
        chat(false, weather()),
        Mode::Complete,
        &[],
        End::Length,
    );
    assert_eq!(read.calls.len(), 1);
    assert!(!finished.called && !finished.cut);
}

#[test]
fn a_stop_cuts_output_as_the_limit_does() {
    let text = format!(
        "a < b\n{}{}",
        call("weather", &[("city", "Paris")]),
        call("time", &[])
    );
    let pieces = tokens(&text, 2);
    let tools = || chat(false, weather());
    // Inside the only call's arguments.
    for (mode, calls) in [(Mode::Complete, 0), (Mode::Streamed, 1)] {
        let (read, finished) = run(&pieces, tools(), mode, &["ris"], End::Stop);
        assert_eq!(read.content, "a < b\n");
        assert_eq!(read.calls.len(), calls);
        assert!(finished.stopped && finished.cut && !finished.called);
    }
    // Inside the second call's name: the first stays.
    let (read, finished) = run(&pieces, tools(), Mode::Complete, &["ime"], End::Stop);
    assert_eq!(read.calls.len(), 1);
    assert!(finished.stopped && finished.cut && !finished.called);
    // Before any call.
    let (read, finished) = run(&pieces, tools(), Mode::Complete, &[" b"], End::Stop);
    assert_eq!((read.content.as_str(), read.calls.len()), ("a <", 0));
    assert!(finished.stopped && !finished.cut);
}

#[test]
fn a_stop_reaches_across_reasoning_and_answer() {
    let pieces = tokens("one two</think>three four", 1);
    let format = || chat(true, Vec::new());
    let (read, finished) = run(&pieces, format(), Mode::Streamed, &["ee f"], End::Stop);
    assert_eq!(
        (read.reasoning.as_str(), read.content.as_str()),
        ("one two", "thr")
    );
    assert!(finished.stopped);
    let (read, _) = run(&pieces, format(), Mode::Streamed, &["two</th"], End::Stop);
    assert_eq!(
        (read.reasoning.as_str(), read.content.as_str()),
        ("one ", "")
    );
}

#[test]
fn nothing_follows_a_stop() {
    let mut output = Output::new(Format::Text, Mode::Streamed, vec!["b".to_owned()]);
    assert_eq!(
        output.push(Piece::Bytes(b"abc")),
        [Delta::Content("a".into())]
    );
    assert!(output.stopped());
    assert!(output.push(Piece::Bytes(b"d")).is_empty());
    assert!(output.finish(End::Stop).deltas.is_empty());
}
