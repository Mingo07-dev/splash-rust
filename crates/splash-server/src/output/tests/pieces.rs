//! The decoder, the stop sequences and the reasoning splitter on their own.

use super::*;
use crate::output::decode::{Decoder, Piece, Tag};
use crate::output::reasoning::Reasoning;
use crate::output::stop::Stops;

fn decode(pieces: &[Piece<'_>]) -> String {
    let mut decoder = Decoder::default();
    let mut text = String::new();
    for &piece in pieces {
        decoder.push(piece, &mut text);
    }
    text
}

#[test]
fn bytes_decode_as_a_lossy_reading_of_the_whole() {
    let samples: [&[u8]; 6] = [
        "a€🌍中".as_bytes(),
        b"a\xffb\xc3(c",
        b"\xe2\x82a",
        b"\xf0\x9f\x8c\x8d\x80\x80",
        b"\xed\xa0\x80z",
        b"ok\xc0\xafz",
    ];
    for bytes in samples {
        let expected = String::from_utf8_lossy(bytes).into_owned();
        for size in 1..=bytes.len() {
            let pieces: Vec<Piece> = bytes.chunks(size).map(Piece::Bytes).collect();
            assert_eq!(decode(&pieces), expected, "{bytes:?} {size}");
        }
    }
}

#[test]
fn an_unfinished_character_is_held_and_dropped_at_the_end() {
    let mut decoder = Decoder::default();
    let mut text = String::new();
    decoder.push(Piece::Bytes(b"a\xe2\x82"), &mut text);
    assert_eq!(text, "a");
    decoder.push(Piece::Bytes(b"\xac\xf0"), &mut text);
    assert_eq!(text, "a€");
}

#[test]
fn a_tag_token_ends_the_run_and_a_spelled_tag_is_text() {
    let pieces = [
        Piece::Bytes(b"<tool_call>\xe2"),
        Piece::Tag(Tag::ToolCall),
        Piece::Tag(Tag::Think),
    ];
    let expected = format!("<tool_call>\u{fffd}{SENTINEL}<tool_call>{SENTINEL}<think>");
    assert_eq!(decode(&pieces), expected);
    // The mark is not a character text may hold.
    let spelled = format!("{SENTINEL}</think>");
    assert_eq!(decode(&[Piece::Bytes(spelled.as_bytes())]), "</think>");
    for tag in Tag::ALL {
        assert_eq!(Tag::from_text(tag.text()), Some(tag));
    }
    assert_eq!(Tag::from_text("<tool>"), None);
}

/// What passes the stops, fed in pieces, and whether one matched.
fn stopped(stops: &[&str], pieces: &[&str]) -> (String, bool) {
    let mut search = Stops::new(stops.iter().map(|&stop| stop.to_owned()).collect());
    let mut passed = String::new();
    for piece in pieces {
        passed.push_str(&search.push(piece));
    }
    let matched = search.matched();
    passed.push_str(&search.finish());
    (passed, matched)
}

#[test]
fn output_is_cut_before_a_stop_however_the_text_is_split() {
    let text = "one two ababac three";
    for (stops, expected) in [
        (&["ababac"][..], "one two "),
        (&["abac", " tw"], "one"),
        (&["three", "two"], "one "),
        (&["zz", "bab"], "one two a"),
    ] {
        for size in 1..=text.len() {
            let passed = stopped(stops, &chunks(text, size));
            assert_eq!(passed, (expected.to_owned(), true), "{stops:?} {size}");
        }
    }
}

#[test]
fn an_end_that_may_begin_a_stop_is_held_until_it_cannot() {
    let mut search = Stops::new(vec!["END".to_owned()]);
    assert_eq!(search.push("to E"), "to ");
    assert_eq!(search.push("N"), "");
    assert_eq!(search.push("o"), "ENo");
    assert_eq!(search.push(" EN"), " ");
    assert_eq!(search.finish(), "EN");
    assert_eq!(stopped(&[], &["a", "b"]), ("ab".to_owned(), false));
    assert_eq!(stopped(&[""], &["ab"]), ("ab".to_owned(), false));
}

#[test]
fn a_tag_is_never_split_by_a_stop() {
    // The stop begins inside a tag, so none of the tag passes.
    let marked = real("go</tool_call> on");
    for size in 1..=marked.len() {
        let passed = stopped(&["call> on"], &chunks(&marked, size));
        assert_eq!(passed, ("go".to_owned(), true), "{size}");
    }
    // A stop is found in the text as read, without the marks.
    let passed = stopped(&["o</tool"], &chunks(&marked, 1));
    assert_eq!(passed, ("g".to_owned(), true));
    // A tag the stop only began to match passes whole.
    let passed = stopped(&["> x"], &chunks(&marked, 1));
    assert_eq!(passed, (marked.clone(), false));
}

/// The reasoning and content of `text` cut in pieces of `size`.
fn split(text: &str, thinking: bool, calls: bool, size: usize) -> (String, String) {
    let mut splitter = Reasoning::new(thinking, calls);
    let mut deltas = Vec::new();
    for chunk in chunks(&real(text), size) {
        splitter.put(chunk, &mut deltas);
    }
    splitter.finish(&mut deltas);
    assert!(deltas.iter().all(|delta| match delta {
        Delta::Reasoning(text) | Delta::Content(text) => !text.is_empty(),
        _ => false,
    }));
    let read = Read::of(&deltas);
    (tags::unmark(&read.reasoning), tags::unmark(&read.content))
}

#[test]
fn the_answer_starts_after_the_newlines_however_the_text_is_cut() {
    let text = "why\n</think>\n\nHi\n\nyou";
    for size in 1..=text.len() {
        assert_eq!(
            split(text, true, false, size),
            ("why\n".into(), "Hi\n\nyou".into())
        );
        assert_eq!(
            split("why\n</think> \n\tHi", true, false, size).1,
            " \n\tHi"
        );
        assert_eq!(split("why</think>\n\n", true, false, size).1, "");
        assert_eq!(split("\n\nHi", false, false, size).1, "\n\nHi");
    }
}

#[test]
fn a_call_ends_the_reasoning_where_a_call_may_follow() {
    let text = "why<tool_call>\n<function=weather>\n</function>\n</tool_call>";
    for size in 1..=text.len() {
        assert_eq!(
            split(text, true, true, size),
            ("why".into(), text[3..].into())
        );
        assert_eq!(split(text, true, false, size), (text.into(), "".into()));
    }
}

#[test]
fn reasoning_that_never_ends_stays_reasoning() {
    assert_eq!(
        split("why</thi", true, true, 1),
        ("why</thi".into(), "".into())
    );
}
