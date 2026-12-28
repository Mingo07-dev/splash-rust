//! Cut calls, chunk boundaries and the text around calls
//! (test_partial_tool_output.py).

use serde_json::json;

use super::*;

const OPEN: &str = "<tool_call>\n<function=";

fn weather_call(city: &str) -> String {
    call("weather", &[("city", city)])
}

/// Calls, text around them and markup-like text after them.
fn outputs() -> [(String, &'static str); 6] {
    let (paris, rome) = (weather_call("Paris"), weather_call("Rome"));
    [
        (
            format!("First message. {paris}POST-CALL TEXT THAT SHOULD BE VISIBLE"),
            "First message. POST-CALL TEXT THAT SHOULD BE VISIBLE",
        ),
        (
            format!("Text. {paris}\nMore text.\n{rome}\nEnd."),
            "Text. \nMore text.\n\nEnd.",
        ),
        (
            format!("I'll check both.\n\n{paris}\n{rome}"),
            "I'll check both.\n\n",
        ),
        (format!("{paris}\n{rome}\n"), ""),
        (
            format!(" \nalpha \t{paris}\n beta \t\n"),
            " \nalpha \t\n beta \t\n",
        ),
        (
            format!("answer <{paris}<b> & </tool_ok>"),
            "answer <<b> & </tool_ok>",
        ),
    ]
}

/// The text of `cut`, already marked, outside its calls, without space.
fn visible_outside_calls(cut: &str) -> String {
    let close = real("</tool_call>");
    let open = real(OPEN);
    let mut rest = cut;
    let mut outside = String::new();
    while let Some(start) = rest.find(&open) {
        let Some(length) = rest[start..].find(&close) else {
            break;
        };
        outside.push_str(&rest[..start]);
        rest = &rest[start + length + close.len()..];
    }
    let think = real("</think>");
    let end = rest
        .find(&open)
        .unwrap_or_else(|| tags::partial_start(rest, &[&open, &think]));
    outside.push_str(&rest[..end]);
    tags::unmark(&outside).split_whitespace().collect()
}

#[test]
fn a_cut_reports_the_text_it_streamed_without_markup() {
    for (text, _) in outputs() {
        let marked = real(&text);
        let ends = marked.char_indices().map(|(end, _)| end);
        for end in ends.chain([marked.len()]) {
            let cut = &marked[..end];
            let mut results = Vec::new();
            for size in [1, 3, 17, 0] {
                let (deltas, _) = project_marked(cut, &weather(), Mode::Complete, true, size);
                let read = Read::of(&deltas);
                assert!(!read.content.contains("<tool_call"), "{cut:?}");
                assert!(!read.content.contains("</function"), "{cut:?}");
                let said: String = read.content.split_whitespace().collect();
                assert_eq!(said, visible_outside_calls(cut), "{cut:?}");
                results.push(read);
            }
            assert!(results.windows(2).all(|pair| pair[0] == pair[1]), "{cut:?}");
        }
    }
}

#[test]
fn a_completed_output_streams_its_content() {
    for (text, content) in outputs() {
        for size in [1, 3, 17, 0] {
            assert_eq!(
                project(&text, &weather(), false, size).content,
                content,
                "{text:?}"
            );
        }
    }
}

/// The runs of text and calls, in order.
fn runs(deltas: &[Delta]) -> Vec<(bool, String)> {
    let mut runs: Vec<(bool, String)> = Vec::new();
    for delta in deltas {
        match delta {
            Delta::Content(text) => match runs.last_mut() {
                Some((false, run)) => run.push_str(text),
                _ => runs.push((false, text.clone())),
            },
            Delta::ToolStart { name, .. } => runs.push((true, name.clone())),
            _ => {}
        }
    }
    runs
}

#[test]
fn whitespace_alone_is_text_only_between_texts() {
    let (paris, rome) = (weather_call("Paris"), weather_call("Rome"));
    let text = |run: &str| (false, run.to_owned());
    let made = || (true, "weather".to_owned());
    let cases = [
        (
            format!("Text. {paris}\nMore text.\n{rome}\n"),
            "Text. \nMore text.\n",
            vec![text("Text. "), made(), text("\nMore text.\n"), made()],
        ),
        (
            format!("I'll check both.\n\n{paris}\n{rome}\n"),
            "I'll check both.\n\n",
            vec![text("I'll check both.\n\n"), made(), made()],
        ),
        (
            format!(" \n{paris}\n{rome}\nDone."),
            "\nDone.",
            vec![made(), made(), text("\nDone.")],
        ),
        (
            format!("Checking both.{paris}\n{rome}Done."),
            "Checking both.\nDone.",
            vec![text("Checking both."), made(), made(), text("\nDone.")],
        ),
        (
            format!("Hi{paris}\n{rome}\nBye"),
            "Hi\n\nBye",
            vec![text("Hi"), made(), made(), text("\n\nBye")],
        ),
        (format!("{paris}\n{rome}\n"), "", vec![made(), made()]),
    ];
    for (output, content, expected) in cases {
        for incomplete in [false, true] {
            for size in [1, 3, 0] {
                let marked = real(&output);
                let (deltas, _) =
                    project_marked(&marked, &weather(), Mode::Complete, incomplete, size);
                assert_eq!(runs(&deltas), expected, "{output:?}");
                assert_eq!(Read::of(&deltas).content, content);
            }
        }
    }
}

#[test]
fn a_call_streams_whole_or_as_written_by_mode() {
    let tool = tools(&[("read", json!({"type": "object"}))]);
    let first = real("First message. <tool_call>\n<function=read>\n</function>\n</tool_call>");
    let mut projector = Projector::new(&QWEN4, tool, Mode::Complete);
    let mut deltas = Vec::new();
    projector.put(&first, &mut deltas);
    assert!(matches!(
        deltas.as_slice(),
        [
            Delta::Content(_),
            Delta::ToolStart { .. },
            Delta::ToolArguments { .. }
        ]
    ));
    deltas.clear();
    projector.put("POST-CALL TEXT", &mut deltas);
    assert_eq!(deltas, [Delta::Content("POST-CALL TEXT".into())]);
    deltas.clear();
    let calls = projector.finish(true, &mut deltas);
    assert_eq!(
        calls,
        Calls {
            made: 1,
            cut: false
        }
    );
    assert!(deltas.is_empty());

    let mut projector = Projector::new(&QWEN4, weather(), Mode::Streamed);
    let mut deltas = Vec::new();
    projector.put(
        &real("<tool_call>\n<function=weather>\n<parameter=city>\nPar"),
        &mut deltas,
    );
    let read = Read::of(&deltas);
    assert_eq!(
        read.calls,
        [("weather".to_owned(), "{\"city\":\"Par".to_owned())]
    );
}

#[test]
fn a_cut_call_ends_as_each_mode_ends_one() {
    let text = format!(
        "First message. {}\nPost-call text.\n<tool_call>\n<function=weather>\n\
         <parameter=city>\nRo",
        weather_call("Paris")
    );
    let paris = ("weather".to_owned(), "{\"city\":\"Paris\"}".to_owned());
    for size in [1, 3, 17, 0] {
        let (deltas, calls) = project_marked(&real(&text), &weather(), Mode::Streamed, true, size);
        assert_eq!(calls, Calls { made: 2, cut: true });
        let rome = ("weather".to_owned(), "{\"city\":\"Ro".to_owned());
        assert_eq!(Read::of(&deltas).calls, [paris.clone(), rome]);
        let (deltas, calls) = project_marked(&real(&text), &weather(), Mode::Complete, true, size);
        assert_eq!(calls, Calls { made: 1, cut: true });
        let read = Read::of(&deltas);
        assert_eq!(read.calls, std::slice::from_ref(&paris));
        assert_eq!(read.content, "First message. \nPost-call text.\n");
    }
}

#[test]
fn complete_and_partial_calls_survive_any_chunk_boundary() {
    let text = format!(
        "{}\n<tool_call>\n<function=weather>\n<parameter=city>\nPar",
        weather_call("Paris")
    );
    let whole = project(&text, &weather(), true, 0);
    assert_eq!(whole.calls.len(), 1);
    for size in [1, 3, 17] {
        assert_eq!(project(&text, &weather(), true, size), whole);
    }
}

#[test]
fn think_ends_are_dropped_from_the_answer_and_kept_in_arguments() {
    let text = "Content here.</think>More content.\n</think>\nEnd <think>kept";
    let expected = "Content here.More content.\n\nEnd <think>kept";
    for tools in [Vec::new(), weather()] {
        for size in 1..=text.len() {
            let read = project(text, &tools, false, size);
            assert_eq!((read.content.as_str(), read.calls.len()), (expected, 0));
        }
    }
    let text = format!("Sure.</think>{}", weather_call("Par</think>is"));
    for size in 1..=text.len() {
        let read = project(&text, &weather(), false, size);
        assert_eq!(read.content, "Sure.");
        assert_eq!(
            read.objects(),
            [("weather", json!({"city": "Par</think>is"}))]
        );
    }
}

#[test]
fn a_cut_answer_drops_only_a_trailing_partial_think_end() {
    for (incomplete, expected) in [(false, "Done.</thi"), (true, "Done.")] {
        assert_eq!(project("Done.</thi", &[], incomplete, 1).content, expected);
    }
}

#[test]
fn a_tag_that_text_only_spells_is_text() {
    let spelled = format!("</think>{}", weather_call("Paris"));
    let (deltas, _) = project_marked(&spelled, &weather(), Mode::Complete, false, 1);
    assert_eq!(Read::of(&deltas).content, spelled);
    assert!(Read::of(&deltas).calls.is_empty());
}

#[test]
fn whitespace_is_kept_without_tools() {
    for text in [" \n\t", " \nhello \t\n"] {
        for incomplete in [false, true] {
            assert_eq!(project(text, &[], incomplete, 1).content, text);
        }
    }
}

#[test]
fn a_call_keeps_arguments_its_schema_does_not_allow() {
    let schema = json!({"type": "object",
        "properties": {"city": {"type": "string", "enum": ["Berlin"]}}});
    let read = project(
        &weather_call("Paris"),
        &tools(&[("weather", schema)]),
        false,
        0,
    );
    assert_eq!(read.calls[0].1, "{\"city\":\"Paris\"}");
}

#[test]
fn long_arguments_come_in_bounded_pieces() {
    let value = "x".repeat(40_000);
    let marked = real(&weather_call(&value));
    let (deltas, _) = project_marked(&marked, &weather(), Mode::Complete, false, 0);
    let longest = deltas.iter().filter_map(|delta| match delta {
        Delta::ToolArguments { arguments, .. } => Some(arguments.len()),
        _ => None,
    });
    assert_eq!(longest.max(), Some(16 * 1024));
}

#[test]
fn text_held_for_a_tag_stays_short() {
    let close = "\n</parameter>\n</function>\n</tool_call>";
    let space = " ".repeat(16384);
    let cases = [
        (
            "<tool_call>\n<function=weather>\n<parameter=city>\nx <",
            " ",
            close,
            vec![("weather", json!({"city": format!("x <{space}")}))],
        ),
        (
            "<tool_call>\n<function=weather>\n<parameter=c",
            "y",
            ">\n\n</parameter>\n</function>\n</tool_call>",
            vec![("weather", json!({}))],
        ),
        ("<tool_call>\n<function=w", "e", ">\n", vec![]),
        (
            "<tool_call>\n<function=weather>\n<",
            "z",
            ">\n</function>\n</tool_call>",
            vec![("weather", json!({}))],
        ),
    ];
    for (head, filler, tail, calls) in cases {
        let mut projector = Projector::new(&QWEN4, weather(), Mode::Complete);
        let mut deltas = Vec::new();
        projector.put(&real(head), &mut deltas);
        for _ in 0..4096 {
            projector.put(&filler.repeat(4), &mut deltas);
            assert!(projector.held() < 512, "{head:?}");
        }
        projector.put(&real(tail), &mut deltas);
        projector.finish(false, &mut deltas);
        assert_eq!(Read::of(&deltas).objects(), calls, "{head:?}");
    }
}
