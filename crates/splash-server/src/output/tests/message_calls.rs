//! Muse Glimmer's calls, each the model's message to a function. Cases
//! translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! dev/tests/server/test_chat_formats.py, MuseCallReadingTests (Apache-2.0; see
//! NOTICE). Changes: every case is read in pieces of every size, streamed and
//! whole.

use super::front::{run, tokens};
use super::messages::{chat, last, message, written};
use super::*;
use crate::output::decode::{Piece, Tag};
use crate::output::syntax::GLIMMER;
use crate::output::tags::{MESSAGE, START};
use crate::output::{End, Finished, Opening, Output};

/// `name` as the template writes it into an attribute.
fn escape(name: &str) -> String {
    let name = name.replace('&', "&amp;").replace('"', "&quot;");
    let name = name.replace('\'', "&#39;").replace('<', "&lt;");
    name.replace('>', "&gt;")
}

/// The block of a call of `name`, as the template writes one.
fn block(name: &str, arguments: &[(&str, &str)]) -> String {
    let parameter = |(key, value): &(&str, &str)| {
        let key = escape(key);
        format!("<atem:parameter name=\"{key}\">{value}</atem:parameter>\n")
    };
    let parameters: String = arguments.iter().map(parameter).collect();
    format!(
        "<atem:function_calls>\n<atem:invoke name=\"{}\">\n{parameters}</atem:invoke>\n\
         </atem:function_calls>",
        escape(name)
    )
}

fn calling(name: &str, arguments: &[(&str, &str)]) -> String {
    message(name, &block(name, arguments))
}

fn offered() -> Vec<Tool> {
    let weather = json!({
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "units": {"enum": ["metric", "imperial"]},
            "detail": {"type": "object"},
        },
        "required": ["city"],
    });
    let time = json!({"type": "object", "properties": {}});
    tools(&[("weather", weather), ("time", time)])
}

fn read_in(turn: &str, size: usize, tools: &[Tool], mode: Mode, end: End) -> (Read, Finished) {
    let format = chat(Opening::Header, tools.to_vec());
    run(&tokens(written(turn), size), format, mode, &[], end)
}

/// What is read of a complete `turn`, the same in pieces of every size and in
/// either mode.
fn read(turn: &str, tools: &[Tool]) -> Read {
    let (whole, _) = read_in(turn, turn.len(), tools, Mode::Complete, End::Stop);
    for size in 1..=turn.len().min(80) {
        for mode in [Mode::Complete, Mode::Streamed] {
            let (read, _) = read_in(turn, size, tools, mode, End::Stop);
            assert_eq!(read, whole, "{size} {mode:?} {turn:?}");
        }
    }
    whole
}

fn calls(calls: &[(&str, &str)]) -> Vec<(String, String)> {
    let owned = |(name, arguments): &(&str, &str)| (name.to_string(), arguments.to_string());
    calls.iter().map(owned).collect()
}

#[test]
fn calls_text_and_reasoning_are_read_in_any_pieces() {
    let turn = message("self", "Look it up.")
        + &message("commentary", "Let me look.")
        + &calling("weather", &[("city", "Paris"), ("days", "3")])
        + &last("time", &block("time", &[]));
    let read = read(&turn, &offered());
    assert_eq!(read.reasoning, "Look it up.");
    assert_eq!(read.content, "Let me look.");
    let expected = [("weather", r#"{"city":"Paris","days":3}"#), ("time", "{}")];
    assert_eq!(read.calls, calls(&expected));

    let (_, finished) = read_in(&turn, 3, &offered(), Mode::Streamed, End::Stop);
    assert!(finished.called && !finished.cut);
}

#[test]
fn values_are_as_written_or_of_their_types() {
    let arguments = [
        ("city", "\n  São Paulo \n"),
        ("days", "3"),
        ("units", "metric"),
        ("detail", r#"{"a": [1, null, true]}"#),
    ];
    let read = read(&last("weather", &block("weather", &arguments)), &offered());
    let expected = "{\"city\":\"\\n  São Paulo \\n\",\"days\":3,\"units\":\"metric\",\
                    \"detail\":{\"a\":[1,null,true]}}";
    assert_eq!(read.calls, calls(&[("weather", expected)]));
    assert_eq!(read.content, "");
}

#[test]
fn a_value_holds_any_tag_but_its_close_before_the_next_one() {
    // The first tag of a message among them: here the token itself.
    let value = "a </atem:parameter>\nb </atem:invoke>\n</atem:function_calls> c \
                 <atem:parameter name=\"x\">d <atem:function_calls>\n<|start|>assistant \
                 to=user<|message|>e";
    let arguments = [("city", value), ("days", "2")];
    let block = block("weather", &arguments);
    for turn in [last("weather", &block), message("weather", &block)] {
        let read = read(&turn, &offered());
        let expected = json!({"city": value, "days": 2});
        assert_eq!(read.objects(), [("weather", expected)]);
    }
}

#[test]
fn names_are_read_from_the_header_and_out_of_their_attributes() {
    let (name, key) = ("we\"ather&co's", "a\"b<c>&d'e &quot;");
    let turn = last(name, &block(name, &[(key, "v")]));
    assert!(turn.contains("name=\"we&quot;ather&amp;co&#39;s\""));
    let read = read(&turn, &tools(&[(name, json!({"type": "object"}))]));
    assert_eq!(read.objects(), [(name, json!({key: "v"}))]);
}

#[test]
fn a_cut_call_is_not_given_whole() {
    let turn = last(
        "weather",
        &block("weather", &[("city", "Paris"), ("days", "3")]),
    );
    let text = written(&turn);
    let close = "</atem:invoke>";
    let whole = text.find(close).unwrap() + close.len();
    let opened = " to=weather<|message|>".len();
    for cut in opened..text.len() {
        let read = |mode| read_in(&text[..cut], 4, &offered(), mode, End::Length);
        let (complete, finished) = read(Mode::Complete);
        let expected = [("weather", r#"{"city":"Paris","days":3}"#)];
        let expected = if cut >= whole { &expected[..] } else { &[] };
        assert_eq!(complete.calls, calls(expected), "{cut}");
        assert_eq!(finished.cut, cut < whole, "{cut}");
        assert!(!finished.called);
        // What was streamed stays.
        let (streamed, finished) = read(Mode::Streamed);
        assert_eq!(streamed.calls.len(), 1, "{cut}");
        assert_eq!(finished.cut, cut < whole, "{cut}");
        assert_eq!(complete.content + &streamed.content, "", "{cut}");
    }
}

#[test]
fn a_message_to_an_offered_tool_is_its_call_whatever_it_holds() {
    let unopened = "<atem:invoke name=\"weather\">\n<atem:parameter name=\"city\">Paris\
                    </atem:parameter>\n</atem:invoke>";
    let as_told = block("weather", &[("city", "Paris")]);
    let drifted = "<invocation><param name=\"city\">Paris</param></invocation>";
    for (body, arguments) in [
        (drifted, "{}"),
        ("Hello", "{}"),
        (r#"{"city": "Paris"}"#, "{}"),
        ("", "{}"),
        (unopened, r#"{"city":"Paris"}"#),
        (&as_told, r#"{"city":"Paris"}"#),
    ] {
        // Named in another case, it is the same tool.
        for name in ["weather", "Weather"] {
            let turn =
                message("commentary", "Looking.") + &message(name, body) + &last("user", "Done.");
            let read = read(&turn, &offered());
            // A blank line sets the texts apart, across the call.
            assert_eq!(read.content, "Looking.\n\nDone.");
            assert_eq!(read.calls, calls(&[("weather", arguments)]), "{body}");
        }
    }
    let turn = last("weather", &drifted[..20]);
    let (read, finished) = read_in(&turn, 5, &offered(), Mode::Complete, End::Length);
    assert!(finished.cut);
    assert_eq!(read, Read::default());
}

#[test]
fn a_message_to_no_tool_is_text_unless_a_block_opens_it() {
    for recipient in ["User", "tool", "lookup"] {
        for body in [
            "Hello",
            r#"{"city": "Paris"}"#,
            "<atem:invoke name=\"weather\">\n",
            "<atem:function",
            "",
        ] {
            let turn = last(recipient, body);
            let read = read(&turn, &offered());
            assert_eq!((read.content, read.calls), (turn, Vec::new()));
        }
    }
    // The turn goes on after it.
    let turn = message("User", "<atem:")
        + &message("self", "Hm.")
        + &calling("time", &[])
        + &last("user", "Noon.");
    let read = read(&turn, &offered());
    assert_eq!(read.content, last("User", "<atem:") + "Noon.");
    assert_eq!(read.calls, calls(&[("time", "{}")]));

    let turn = last("lookup", &block("lookup", &[("days", "3")]));
    let read = self::read(&turn, &offered());
    assert_eq!(read.calls, calls(&[("lookup", r#"{"days":"3"}"#)]));
}

#[test]
fn a_call_is_streamed_once_it_is_known_to_be_one() {
    let format = chat(Opening::Header, offered());
    let mut output = Output::new(format, Mode::Streamed, Vec::new());
    let mut push = |text: &str| -> Vec<Delta> {
        let pieces = tokens(text, text.len());
        pieces
            .into_iter()
            .flat_map(|piece| output.push(piece))
            .collect()
    };
    let start = |index, name: &str| Delta::ToolStart {
        index,
        name: name.to_owned(),
    };
    // A message of text may bear the name of a tool that was not offered.
    assert_eq!(push(" to=lookup<|message|><atem:function_call"), []);
    assert_eq!(push("s>\n")[0], start(0, "lookup"));
    push("</atem:invoke><|eom|>");
    assert_eq!(
        push("<|start|>assistant to=weather<|message|>")[0],
        start(1, "weather")
    );
}

#[test]
fn a_call_cut_before_it_is_known_to_be_one_was_not_given() {
    for (name, made) in [("lookup", 0), ("weather", 1)] {
        let mut projector = Projector::new(&GLIMMER, offered(), Mode::Streamed);
        let mut deltas = Vec::new();
        let opening = format!("{START}assistant to={name}{MESSAGE}<atem:function");
        projector.put(&opening, &mut deltas);
        assert_eq!(
            projector.finish(true, &mut deltas),
            Calls { made, cut: true }
        );
        assert_eq!(Read::of(&deltas).calls.len(), made);
        assert_eq!(Read::of(&deltas).content, "");
    }
}

#[test]
fn a_call_ends_at_the_close_of_its_invoke() {
    let as_told = block("weather", &[("city", "Paris"), ("days", "3")]);
    let without_close = as_told
        .strip_suffix("\n</atem:function_calls>")
        .unwrap()
        .to_owned();
    let in_one_line = as_told.replace('\n', "");
    let open_lines = without_close.replace("\n</atem:invoke>", "</atem:invoke>\n\n");
    for block in [
        as_told.clone() + "\n",
        as_told,
        without_close,
        in_one_line,
        open_lines,
    ] {
        for (turn, content) in [
            (message("weather", &block) + &last("user", "Done."), "Done."),
            (last("weather", &block), ""),
        ] {
            let read = read(&turn, &offered());
            let expected = [("weather", r#"{"city":"Paris","days":3}"#)];
            assert_eq!(read.calls, calls(&expected), "{block}");
            assert_eq!(read.content, content, "{block}");
        }
    }
}

#[test]
fn a_call_its_message_ends_in_is_closed() {
    let whole = block("weather", &[("city", "Paris")]);
    for (kept, arguments) in [
        ("Paris</atem:par", r#"{"city":"Paris"}"#),
        ("Pa", r#"{"city":"Pa"}"#),
        ("name=\"ci", "{}"),
        ("<atem:invoke", "{}"),
    ] {
        let cut = &whole[..whole.find(kept).unwrap() + kept.len()];
        let turn = message("weather", cut) + &last("user", "Done.");
        let read = read(&turn, &offered());
        assert_eq!(read.calls, calls(&[("weather", arguments)]), "{kept}");
        assert_eq!(read.content, "Done.");
    }
    // A header that opens without that end closes it too, but in a value.
    let turn = last("weather", "Hm.") + &last("user", "Done.");
    let read = read(&turn, &offered());
    assert_eq!(read.calls, calls(&[("weather", "{}")]));
    assert_eq!(read.content, "Done.");
}

#[test]
fn output_cut_in_a_header_may_cut_a_call() {
    let turn = message("self", "Plan.")
        + &message("user", "Sunny.")
        + &last("weather", &block("weather", &[]));
    let pieces = tokens(written(&turn), 1000);
    let named = pieces.len() - 2;
    assert!(matches!(pieces[named], Piece::Tag(Tag::Message)));
    for cut in 0..pieces.len() {
        let format = chat(Opening::Header, offered());
        let (read, finished) = run(&pieces[..cut], format, Mode::Complete, &[], End::Length);
        assert!("Sunny.".starts_with(&read.content), "{read:?}");
        assert!(read.calls.is_empty());
        assert_eq!(finished.cut, cut >= named, "{cut}");
    }
}

#[test]
fn a_block_in_an_answer_is_text() {
    let quoted = "Write:\n".to_owned() + &block("weather", &[("city", "Paris")]);
    let read = read(&last("user", &quoted), &offered());
    assert_eq!((read.content, read.calls), (quoted, Vec::new()));
}

#[test]
fn without_tools_a_call_is_text() {
    let call = last("weather", &block("weather", &[]));
    let read = read(&(message("user", "Here: ") + &call), &[]);
    assert_eq!(read.content, format!("Here: {call}"));
    assert!(read.calls.is_empty());
}

#[test]
fn a_stop_inside_a_call_cuts_it() {
    let turn = last("weather", &block("weather", &[("city", "Paris")]));
    let pieces = tokens(written(&turn), 2);
    for (stop, cut) in [("Par", true), ("</atem:function_calls>", false)] {
        let format = chat(Opening::Header, offered());
        let (read, finished) = run(&pieces, format, Mode::Complete, &[stop], End::Stop);
        assert!(finished.stopped);
        assert_eq!((finished.cut, read.calls.is_empty()), (cut, cut), "{stop}");
    }
}

#[test]
fn whatever_the_model_writes_is_read_the_same_in_any_pieces() {
    let parts = [
        "<|start|>assistant to=weather<|message|>",
        "<|start|>",
        "<|message|>",
        "<|eom|>",
        "assistant",
        " to=",
        "self",
        "user",
        "weather",
        "nobody",
        "<atem:function_calls>",
        "<atem:invoke name=\"weather\">",
        "<atem:parameter name=\"",
        "city\">",
        "days\">",
        "</atem:parameter>",
        "</atem:invoke>",
        "</atem:function_calls>",
        "\n",
        "é\u{FDD0}",
        "{\"a\": 1",
    ];
    // Numbers in no order, the same every time.
    let mut state = 1_u64;
    let mut draw = |below: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 33) as usize % below
    };
    let mut calls = 0;
    for _ in 0..2000 {
        let turn: String = (0..1 + draw(24))
            .map(|_| parts[draw(parts.len())])
            .collect();
        let whole = read_in(&turn, turn.len(), &offered(), Mode::Complete, End::Stop).0;
        for size in [1, 7] {
            for mode in [Mode::Complete, Mode::Streamed] {
                let (read, _) = read_in(&turn, size, &offered(), mode, End::Stop);
                assert_eq!(read, whole, "{size} {mode:?} {turn:?}");
            }
            read_in(&turn, size, &offered(), Mode::Streamed, End::Length);
        }
        calls += whole.calls.len();
        for (_, arguments) in whole.calls {
            let arguments = serde_json::from_str::<Value>(&arguments);
            assert!(arguments.is_ok_and(|value| value.is_object()), "{turn:?}");
        }
    }
    assert!(calls > 1000, "{calls}");
}
