//! Muse Glimmer's messages. Cases translated in part from paperniuk/splash
//! 1.9.1-m1.1 (353ce8f3), dev/tests/server/test_chat_formats.py, MuseReadingTests
//! (Apache-2.0; see NOTICE).

use super::front::{run, tokens};
use super::*;
use crate::output::decode::{Piece, Tag};
use crate::output::{End, Format, Opening, Output};

/// A message as the model writes one that another follows.
pub(super) fn message(recipient: &str, text: &str) -> String {
    format!("{}<|eom|>", last(recipient, text))
}

/// The same, ended by a stop token, which is not passed on.
pub(super) fn last(recipient: &str, text: &str) -> String {
    format!("<|start|>assistant to={recipient}<|message|>{text}")
}

/// What the model writes of `turn`, whose first message the prompt begins.
pub(super) fn written(turn: &str) -> &str {
    turn.strip_prefix("<|start|>assistant").unwrap_or(turn)
}

pub(super) fn chat(opening: Opening, tools: Vec<Tool>) -> Format {
    Format::Chat { opening, tools }
}

/// What is read of `turn`, the same in pieces of every size.
pub(super) fn read(turn: &str, opening: Opening, tools: &[Tool], end: End) -> Read {
    let text = written(turn);
    let read = |size| {
        let format = chat(opening, tools.to_vec());
        run(&tokens(text, size), format, Mode::Streamed, &[], end).0
    };
    let whole = read(text.len() + 1);
    for size in 1..=text.len() {
        assert_eq!(read(size), whole, "{size} {turn:?}");
    }
    whole
}

/// The reasoning and the content of `turn`, which calls nothing.
fn split(turn: &str) -> (String, String) {
    let read = read(turn, Opening::Header, &[], End::Stop);
    assert!(read.calls.is_empty());
    (read.reasoning, read.content)
}

#[test]
fn a_message_is_read_by_its_recipient() {
    for (turn, reasoning, content) in [
        (
            message("self", "Plan.") + &last("user", "Answer"),
            "Plan.",
            "Answer",
        ),
        (last("user", "Just <b>this</b>."), "", "Just <b>this</b>."),
        (
            message("self", "a")
                + &message("commentary", "b")
                + &message("self", "c")
                + &last("user", "d"),
            "ac",
            "b\n\nd",
        ),
        // The model may close its answer as a message another follows.
        (message("user", "Done."), "", "Done."),
        (String::new(), "", ""),
    ] {
        for tools in [Vec::new(), weather()] {
            let read = read(&turn, Opening::Header, &tools, End::Stop);
            assert_eq!(
                (read.reasoning.as_str(), read.content.as_str()),
                (reasoning, content)
            );
            assert!(read.calls.is_empty());
        }
    }
}

#[test]
fn reasoning_after_text_comes_in_its_order() {
    let turn = message("commentary", "b") + &message("self", "c") + &last("user", "d");
    let format = chat(Opening::Header, Vec::new());
    let mut output = Output::new(format, Mode::Streamed, Vec::new());
    let pieces = tokens(written(&turn), 100);
    let deltas: Vec<Delta> = pieces
        .iter()
        .flat_map(|&piece| output.push(piece))
        .collect();
    let read = [
        Delta::Content("b".into()),
        Delta::Reasoning("c".into()),
        Delta::Content("\n\n".into()),
        Delta::Content("d".into()),
    ];
    assert_eq!(deltas, read);
}

#[test]
fn a_blank_line_sets_the_texts_of_two_messages_apart() {
    let (first, second) = ("Checking the weather for you.", "I'll check the weather.");
    let both = format!("{first}\n\n{second}");
    for (turn, reasoning, content) in [
        (
            message("commentary", first) + &last("user", second),
            "",
            both.as_str(),
        ),
        (
            message("self", "Plan.")
                + &message("commentary", first)
                + &message("self", "Now answer.")
                + &last("user", second),
            "Plan.Now answer.",
            &both,
        ),
        (message("user", first) + &message("user", second), "", &both),
        (
            message("commentary", "a") + &message("commentary", "b") + &last("user", "c"),
            "",
            "a\n\nb\n\nc",
        ),
        // No break before the first text, nor for a message without any.
        (
            message("self", "Plan.") + &last("user", second),
            "Plan.",
            second,
        ),
        (message("commentary", first) + &last("user", ""), "", first),
        (
            message("commentary", "") + &last("user", second),
            "",
            second,
        ),
    ] {
        assert_eq!(split(&turn), (reasoning.into(), content.into()), "{turn}");
    }
}

#[test]
fn output_cut_inside_the_reasoning_ends_in_it() {
    let format = chat(Opening::Header, Vec::new());
    let mut output = Output::new(format, Mode::Streamed, Vec::new());
    for piece in tokens(" to=self<|message|>Still", 3) {
        output.push(piece);
    }
    assert!(output.in_reasoning());
    let read = read(&last("self", "Still"), Opening::Header, &[], End::Length);
    assert_eq!(
        (read.reasoning.as_str(), read.content.as_str()),
        ("Still", "")
    );
}

#[test]
fn an_answer_the_prompt_opened_goes_on_as_text() {
    let turn = String::from("Sunny.<|eom|>") + &message("self", "Hm.") + &last("user", "Warm.");
    let read = read(&turn, Opening::Message, &[], End::Stop);
    assert_eq!(
        (read.reasoning.as_str(), read.content.as_str()),
        ("Hm.", "Sunny.\n\nWarm.")
    );
}

#[test]
fn reasoning_the_client_did_not_ask_for_is_not_given() {
    let turn = message("self", "Plan.")
        + &message("commentary", "Looking.")
        + &message("self", "Go on.")
        + &last("user", "Sunny.");
    let read = read(&turn, Opening::HeaderUnseen, &[], End::Stop);
    assert_eq!(read.reasoning, "");
    assert_eq!(read.content, "Looking.\n\nSunny.");
}

#[test]
fn a_message_to_nobody_known_is_text_with_its_header() {
    for turn in [
        last("User", "Hello"),
        last("lookup", ""),
        last("selfish", "a < b"),
        "<|start|>assistant<|message|>Hello".to_owned(),
        "<|start|>assistant says<|message|>Hello".to_owned(),
        // Without tools a call is what the model wrote.
        last("weather", "<atem:function_calls>\n</atem:function_calls>"),
    ] {
        assert_eq!(split(&turn), (String::new(), turn.clone()));
    }
    // It is no message to the user: nothing sets it apart.
    let turn = message("User", "Hello") + &last("user", "Noon.");
    assert_eq!(split(&turn).1, last("User", "Hello") + "Noon.");
    // A header that does not end is no header.
    let endless = "word ".repeat(100);
    assert_eq!(split(&endless).1, format!("<|start|>assistant{endless}"));
}

#[test]
fn output_cut_in_a_header_writes_nothing_of_it() {
    let turn = message("self", "Plan.") + &message("user", "Sunny.") + &last("commentary", "");
    let text = written(&turn);
    for cut in 0..=text.len() {
        let pieces = tokens(&text[..cut], 1);
        // A tag is one token.
        if pieces
            .iter()
            .any(|piece| matches!(piece, Piece::Bytes(b"<")))
        {
            continue;
        }
        for end in [End::Stop, End::Length] {
            let format = chat(Opening::Header, Vec::new());
            let (read, _) = run(&pieces, format, Mode::Complete, &[], end);
            assert!("Plan.".starts_with(&read.reasoning), "{cut} {read:?}");
            assert!("Sunny.".starts_with(&read.content), "{cut} {read:?}");
        }
    }
}

#[test]
fn a_stop_is_not_searched_for_in_a_header() {
    let turn = message("self", "Check the sky.")
        + &message("commentary", "Looking.")
        + &last("user", "Sunny today, user.");
    let stopped = |stop: &str, opening: Opening, turn: &str| {
        let whole = tokens(written(turn), 1);
        let format = chat(opening, Vec::new());
        let (read, finished) = run(&whole, format, Mode::Streamed, &[stop], End::Stop);
        (read.reasoning, read.content, finished.stopped)
    };
    let (sky, all) = ("Check the sky.", "Looking.\n\nSunny today, user.");
    for (stop, reasoning, content, found) in [
        ("assistant", sky, all, false),
        ("user", sky, "Looking.\n\nSunny today, ", true),
        ("self", sky, all, false),
        ("to=", sky, all, false),
        ("commentary", sky, all, false),
        ("Sunny", sky, "Looking.", true),
        (".", "Check the sky", "", true),
        // One that a header would complete, or begin.
        ("Check the sky.<|eom|><|start|>assistant", sky, all, false),
        ("user<|message|>", sky, all, false),
        ("sky", "Check the ", "", true),
    ] {
        assert_eq!(
            stopped(stop, Opening::Header, &turn),
            (reasoning.into(), content.into(), found),
            "{stop}"
        );
    }
    // Nor in reasoning the client does not see.
    let unseen = |stop, turn: &str| stopped(stop, Opening::HeaderUnseen, turn);
    assert_eq!(unseen("sky", &turn), (String::new(), all.into(), false));
    assert_eq!(
        unseen("Looking", &turn),
        (String::new(), String::new(), true)
    );
    let later = message("commentary", "Looking.")
        + &message("self", "Check the sky.")
        + &last("user", "Sunny.");
    assert_eq!(
        unseen("sky", &later),
        (String::new(), "Looking.\n\nSunny.".into(), false)
    );
}

#[test]
fn text_held_for_a_stop_is_given_where_its_message_ends() {
    let format = chat(Opening::Message, Vec::new());
    let mut output = Output::new(format, Mode::Streamed, vec!["END".to_owned()]);
    assert_eq!(
        output.push(Piece::Bytes(b"the E")),
        [Delta::Content("the ".into())]
    );
    assert_eq!(
        output.push(Piece::Tag(Tag::Eom)),
        [Delta::Content("E".into())]
    );
    // The stop does not go on in the next one.
    for piece in tokens("<|start|>assistant to=user<|message|>ND", 100) {
        output.push(piece);
    }
    assert!(!output.stopped());
}

#[test]
fn a_header_spelled_in_text_is_text() {
    let quoted = format!("It writes {} there.", message("self", "x"));
    let pieces = [
        Piece::Bytes(b" to=user"),
        Piece::Tag(Tag::Message),
        Piece::Bytes(quoted.as_bytes()),
    ];
    let format = chat(Opening::Header, weather());
    let (read, _) = run(&pieces, format, Mode::Complete, &[], End::Stop);
    assert_eq!((read.reasoning.as_str(), read.content), ("", quoted));
}

#[test]
fn a_header_opens_where_the_message_before_it_did_not_close() {
    let turn = last("self", "Plan.") + &last("user", "Answer");
    assert_eq!(split(&turn), ("Plan.".into(), "Answer".into()));
    // A tag out of place is text.
    let turn = last("user", "a<|message|>b");
    assert_eq!(split(&turn).1, "a<|message|>b");
}

#[test]
fn its_tags_are_nothing_in_a_text_completion() {
    let pieces = tokens(" to=user<|message|>Paris<|eom|><|start|>x", 1);
    let (read, _) = run(&pieces, Format::Text, Mode::Complete, &["user"], End::Stop);
    assert_eq!(read.content, " to=");
    let (read, _) = run(&pieces, Format::Text, Mode::Complete, &["rP"], End::Stop);
    assert_eq!(read.content, " to=use");
    let (read, _) = run(&pieces, Format::Text, Mode::Complete, &[], End::Stop);
    assert_eq!(read.content, " to=userParisx");
}
