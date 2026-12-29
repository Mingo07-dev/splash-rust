//! Tables and cases translated in part from paperniuk/splash 1.8.2-m1
//! (9fbac1ee), dev/tests/tool_output.py and dev/tests/server/
//! test_tool_call_reading.py, test_partial_tool_output.py,
//! test_tool_unicode.py and test_tool_calls.py (Apache-2.0; see NOTICE).
//! Changes: only the Qwen4 cases, without HTTP, and a tag written as a token
//! is marked in the text ([`real`]).

use serde_json::{Value, json};

use super::projector::{Calls, Projector};
use super::syntax::QWEN4;
use super::tags::{self, SENTINEL};
use super::{Delta, Mode, Tool};

mod bracketed;
mod calls;
mod conversions;
mod front;
mod message_calls;
mod messages;
mod pieces;
mod reading;

/// `text` with each tag in it, or the start of one that ends it, written as a
/// token.
fn real(text: &str) -> String {
    let mut marked = String::new();
    for (index, character) in text.char_indices() {
        let rest = &text[index..];
        let tag = ["<tool_call>", "</tool_call>", "</think>"];
        let cut = |tag: &str| rest.len() > 1 && tag.starts_with(rest);
        if tag.iter().any(|tag| rest.starts_with(tag) || cut(tag)) {
            marked.push(SENTINEL);
        }
        marked.push(character);
    }
    marked
}

/// A call of `name` as the model writes one.
fn call(name: &str, arguments: &[(&str, &str)]) -> String {
    let parameters: String = arguments
        .iter()
        .map(|(key, value)| format!("<parameter={key}>\n{value}\n</parameter>\n"))
        .collect();
    format!("<tool_call>\n<function={name}>\n{parameters}</function>\n</tool_call>")
}

fn tools(schemas: &[(&str, Value)]) -> Vec<Tool> {
    schemas
        .iter()
        .map(|(name, parameters)| Tool {
            name: (*name).to_owned(),
            parameters: parameters.clone(),
        })
        .collect()
}

fn weather() -> Vec<Tool> {
    let schema = json!({"type": "object", "properties": {"city": {"type": "string"}},
                        "required": ["city"]});
    tools(&[("weather", schema)])
}

/// What a list of deltas amounts to.
#[derive(Debug, Default, PartialEq)]
struct Read {
    reasoning: String,
    content: String,
    /// Each call's name and arguments.
    calls: Vec<(String, String)>,
}

impl Read {
    fn of(deltas: &[Delta]) -> Read {
        let mut read = Read::default();
        for delta in deltas {
            match delta {
                Delta::Reasoning(text) => read.reasoning.push_str(text),
                Delta::Content(text) => read.content.push_str(text),
                Delta::ToolStart { index, name } => {
                    assert_eq!(*index, read.calls.len());
                    read.calls.push((name.clone(), String::new()));
                }
                Delta::ToolArguments { index, arguments } => {
                    assert_eq!(*index + 1, read.calls.len());
                    read.calls[*index].1.push_str(arguments);
                }
            }
        }
        read
    }

    /// Each call with its arguments read, which must be an object.
    fn objects(&self) -> Vec<(&str, Value)> {
        self.calls
            .iter()
            .map(|(name, arguments)| {
                let value: Value = serde_json::from_str(arguments).expect(arguments);
                assert!(value.is_object(), "{arguments}");
                (name.as_str(), value)
            })
            .collect()
    }
}

/// `text` cut in pieces of `size` characters; whole if 0.
fn chunks(text: &str, size: usize) -> Vec<&str> {
    let mut starts: Vec<usize> = text.char_indices().map(|(index, _)| index).collect();
    starts.push(text.len());
    let size = if size == 0 { starts.len() } else { size };
    let ends = starts.iter().copied().step_by(size).skip(1);
    let mut bounds: Vec<usize> = std::iter::once(0).chain(ends).collect();
    bounds.push(text.len());
    bounds
        .windows(2)
        .map(|pair| &text[pair[0]..pair[1]])
        .filter(|chunk| !chunk.is_empty())
        .collect()
}

/// Reads `marked`, its tags already written as tokens, in pieces of `size`.
fn project_marked(
    marked: &str,
    tools: &[Tool],
    mode: Mode,
    incomplete: bool,
    size: usize,
) -> (Vec<Delta>, Calls) {
    let mut projector = Projector::new(&QWEN4, tools.to_vec(), mode);
    let mut deltas = Vec::new();
    for chunk in chunks(marked, size) {
        projector.put(chunk, &mut deltas);
    }
    let calls = projector.finish(incomplete, &mut deltas);
    assert!(
        deltas
            .iter()
            .all(|delta| !format!("{delta:?}").contains(SENTINEL))
    );
    (deltas, calls)
}

/// Reads `text`, every tag in it a token, as a complete answer does.
fn project(text: &str, tools: &[Tool], incomplete: bool, size: usize) -> Read {
    Read::of(&project_marked(&real(text), tools, Mode::Complete, incomplete, size).0)
}

#[test]
fn marks_are_removed_from_text() {
    assert_eq!(tags::unmark(&real("a</think>b")), "a</think>b");
}
