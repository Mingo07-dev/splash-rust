//! NemoChonk's answers.

use super::front::{run, tokens};
use super::*;
use crate::output::decode::{Piece, Tag};
use crate::output::{End, Finished, Format, Opening, Output};

fn chat(thinking: bool, tools: Vec<Tool>) -> Format {
    Format::Chat {
        opening: Opening::Bracketed { thinking },
        tools,
    }
}

fn read_in(text: &str, size: usize, format: Format, mode: Mode, end: End) -> (Read, Finished) {
    run(&tokens(text, size), format, mode, &[], end)
}

/// What is read of a complete answer that begins in its reasoning, the same
/// in pieces of every size and in either mode.
fn read(text: &str, tools: &[Tool]) -> Read {
    let format = || chat(true, tools.to_vec());
    let (whole, _) = read_in(text, text.len(), format(), Mode::Complete, End::Stop);
    for size in 1..=text.len() {
        for mode in [Mode::Complete, Mode::Streamed] {
            let (read, _) = read_in(text, size, format(), mode, End::Stop);
            assert_eq!(read, whole, "{size} {mode:?} {text:?}");
        }
    }
    whole
}

fn called(name: &str, arguments: &str) -> (String, String) {
    (name.to_owned(), arguments.to_owned())
}

#[test]
fn reasoning_text_and_calls_are_read_in_any_pieces() {
    let text = "Look it up 🌍.\n[/THINK]\n\nLet me see.\
                [TOOL_CALLS]weather[ARGS]{\"city\": \"Zürich\", \"near\": {\"km\": [1, 2]}}\
                [TOOL_CALLS]Weather[ARGS] {\"city\": \"a } \\\" ] b\"}";
    let read = read(text, &weather());
    assert_eq!(read.reasoning, "Look it up 🌍.\n");
    assert_eq!(read.content, "Let me see.");
    let calls = [
        called(
            "weather",
            "{\"city\": \"Zürich\", \"near\": {\"km\": [1, 2]}}",
        ),
        called("weather", "{\"city\": \"a } \\\" ] b\"}"),
    ];
    assert_eq!(read.calls, calls);
}

#[test]
fn what_follows_the_arguments_is_text_and_white_space_is_not() {
    let call = "[/THINK][TOOL_CALLS]weather[ARGS]{}";
    assert_eq!(read(&format!("{call}\n "), &weather()).content, "");
    let read = read(&format!("{call}\nDone."), &weather());
    assert_eq!(read.content, "\nDone.");
    assert_eq!(read.calls, [called("weather", "{}")]);
}

#[test]
fn a_call_without_arguments_has_an_empty_object() {
    let read = read(
        "[/THINK][TOOL_CALLS]time[ARGS][TOOL_CALLS]time[ARGS] ",
        &weather(),
    );
    assert_eq!(read.calls, [called("time", "{}"), called("time", "{}")]);
}

#[test]
fn a_call_ends_the_reasoning_and_the_reasoning_may_return() {
    let read = read(
        "hm[TOOL_CALLS]weather[ARGS]{}[THINK] so[/THINK]Yes",
        &weather(),
    );
    assert_eq!(read.reasoning, "hm so");
    assert_eq!(read.content, "Yes");
    assert_eq!(read.calls, [called("weather", "{}")]);
}

#[test]
fn a_name_that_no_arguments_follow_is_text() {
    for (text, content) in [
        (
            "[/THINK][TOOL_CALLS]weather",
            "[TOOL_CALLS]weather".to_owned(),
        ),
        (
            "[/THINK][TOOL_CALLS] [ARGS]{}",
            "[TOOL_CALLS] [ARGS]{}".to_owned(),
        ),
        (
            &format!("[/THINK][TOOL_CALLS]{}", "x".repeat(300)),
            format!("[TOOL_CALLS]{}", "x".repeat(300)),
        ),
    ] {
        let read = read(text, &weather());
        assert_eq!(read.content, content);
        assert!(read.calls.is_empty());
    }
}

#[test]
fn without_tools_a_call_is_text() {
    let call = "[TOOL_CALLS]weather[ARGS]{}";
    let read = read(&format!("a[/THINK]{call}"), &[]);
    assert_eq!(read.content, call);
    assert!(read.calls.is_empty());
}

#[test]
fn spelled_tags_are_text() {
    let spelled = b"[/THINK] [TOOL_CALLS]weather[ARGS]{}";
    let pieces = [
        Piece::Bytes(spelled),
        Piece::Tag(Tag::BracketThinkEnd),
        Piece::Bytes(spelled),
    ];
    let format = chat(true, weather());
    let (read, _) = run(&pieces, format, Mode::Streamed, &[], End::Stop);
    let spelled = String::from_utf8_lossy(spelled);
    assert_eq!(
        (read.reasoning, read.content),
        (spelled.to_string(), spelled.to_string())
    );
    assert!(read.calls.is_empty());
}

#[test]
fn a_cut_call_is_given_only_where_it_already_was() {
    let text = "[TOOL_CALLS]weather[ARGS]{\"city\": \"Pa";
    for (mode, calls) in [
        (Mode::Complete, vec![]),
        (Mode::Streamed, vec![called("weather", "{\"city\": \"Pa")]),
    ] {
        let format = chat(false, weather());
        let (read, finished) = read_in(text, 3, format, mode, End::Length);
        assert_eq!(read.calls, calls);
        assert!(finished.cut && !finished.called);
    }
    let format = chat(false, weather());
    let (read, finished) = read_in("[TOOL_CALLS]wea", 3, format, Mode::Streamed, End::Length);
    assert_eq!(read, Read::default());
    assert!(finished.cut && !finished.called);
}

#[test]
fn a_whole_call_is_called_and_a_stop_cuts_it() {
    let text = "[TOOL_CALLS]weather[ARGS]{\"city\": \"Paris\"}";
    for mode in [Mode::Complete, Mode::Streamed] {
        let format = chat(false, weather());
        let (_, finished) = read_in(text, 3, format, mode, End::Stop);
        assert!(finished.called && !finished.cut);
        let format = chat(false, weather());
        let (_, finished) = run(&tokens(text, 3), format, mode, &["ris"], End::Stop);
        assert!(finished.stopped && finished.cut && !finished.called);
    }
}

#[test]
fn a_streamed_call_comes_as_it_is_written() {
    let mut output = Output::new(chat(false, weather()), Mode::Streamed, Vec::new());
    let mut given = Vec::new();
    for piece in tokens("[TOOL_CALLS]weather[ARGS]{\"city\"", 100) {
        given.extend(output.push(piece));
    }
    let start = Delta::ToolStart {
        index: 0,
        name: "weather".to_owned(),
    };
    let arguments = Delta::ToolArguments {
        index: 0,
        arguments: "{\"city\"".to_owned(),
    };
    assert_eq!(given, [start, arguments]);
}
