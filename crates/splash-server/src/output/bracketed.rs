//! Reads NemoChonk's answer: `[THINK]` and `[/THINK]` around the reasoning, and
//! each call as `[TOOL_CALLS]`, a name, `[ARGS]` and a JSON object.
//!
//! The format is Mistral's own (mistral-common, v15), told by its tokens: text
//! that spells a tag stays text.

use super::content::Content;
use super::decode::Tag;
use super::projector::{Calls, give, offered};
use super::tags::unmark;
use super::{Delta, Mode, Tool};

/// The longest function name, in characters.
const MAX_NAME_LENGTH: usize = 256;

#[derive(Debug)]
enum State {
    Reasoning,
    /// The reasoning ended with its tag; newlines before the answer are not
    /// part of it.
    AfterThink,
    Text,
    /// A function's name, up to `[ARGS]`.
    Name(String),
    Arguments(Arguments),
}

/// A call's arguments as they are read.
#[derive(Debug, Default)]
struct Arguments {
    /// The name, until the call is given to the client.
    name: String,
    unsent: String,
    /// Something of them was read.
    begun: bool,
    /// How many objects and lists are open.
    depth: usize,
    in_string: bool,
    escaped: bool,
}

impl Arguments {
    /// Takes `text` up to the end of the JSON object; gives how much of it
    /// that is, if it ends there.
    fn read(&mut self, text: &str) -> Option<usize> {
        for (at, character) in text.char_indices() {
            if !self.begun && character.is_whitespace() {
                continue;
            }
            self.begun = true;
            self.unsent.push(character);
            match character {
                _ if self.escaped => self.escaped = false,
                '\\' if self.in_string => self.escaped = true,
                '"' => self.in_string = !self.in_string,
                _ if self.in_string => {}
                '{' | '[' => self.depth += 1,
                '}' | ']' => {
                    self.depth = self.depth.saturating_sub(1);
                    if self.depth == 0 {
                        return Some(at + character.len_utf8());
                    }
                }
                _ => {}
            }
        }
        None
    }
}

#[derive(Debug)]
pub struct Bracketed {
    state: State,
    tools: Vec<String>,
    mode: Mode,
    content: Content,
    calls: usize,
}

impl Bracketed {
    pub fn new(thinking: bool, tools: Vec<Tool>, mode: Mode) -> Bracketed {
        Bracketed {
            state: if thinking {
                State::Reasoning
            } else {
                State::Text
            },
            content: Content::new(!tools.is_empty()),
            tools: tools.into_iter().map(|tool| tool.name).collect(),
            mode,
            calls: 0,
        }
    }

    pub fn in_reasoning(&self) -> bool {
        matches!(self.state, State::Reasoning)
    }

    pub fn in_call(&self) -> bool {
        matches!(self.state, State::Name(_) | State::Arguments(_))
    }

    /// Whether `tag` parts the answer here; if not it is text. A call ends the
    /// reasoning, as its token stands for nothing else.
    pub fn frames(&self, tag: Tag) -> bool {
        match tag {
            Tag::BracketThink | Tag::BracketThinkEnd => true,
            Tag::Calls => !self.tools.is_empty(),
            Tag::Args => matches!(self.state, State::Name(_)),
            _ => false,
        }
    }

    /// Takes a tag that [`Bracketed::frames`].
    pub fn frame(&mut self, tag: Tag, deltas: &mut Vec<Delta>) {
        match (tag, std::mem::replace(&mut self.state, State::Text)) {
            (Tag::Args, State::Name(name)) => self.open_call(&name, deltas),
            (_, state) => {
                let reasoned = matches!(state, State::Reasoning);
                self.leave(state, deltas);
                self.state = match tag {
                    Tag::BracketThink => State::Reasoning,
                    Tag::Calls => State::Name(String::new()),
                    _ if reasoned => State::AfterThink,
                    _ => State::Text,
                };
            }
        }
    }

    /// Takes marked text.
    pub fn put(&mut self, text: &str, deltas: &mut Vec<Delta>) {
        let mut text = text;
        if matches!(self.state, State::AfterThink) {
            text = text.trim_start_matches('\n');
            if !text.is_empty() {
                self.state = State::Text;
            }
        }
        if text.is_empty() {
            return;
        }
        match &mut self.state {
            State::Reasoning => deltas.push(Delta::Reasoning(unmark(text))),
            State::AfterThink | State::Text => self.content.push(text, deltas),
            State::Name(name) => {
                name.push_str(text);
                if name.chars().count() > MAX_NAME_LENGTH {
                    let state = std::mem::replace(&mut self.state, State::Text);
                    self.leave(state, deltas);
                }
            }
            State::Arguments(arguments) => {
                let text = unmark(text);
                let end = arguments.read(&text);
                if self.mode == Mode::Streamed {
                    give(self.calls, &mut arguments.unsent, deltas);
                }
                if let Some(end) = end {
                    let state = std::mem::replace(&mut self.state, State::Text);
                    self.leave(state, deltas);
                    self.put(&text[end..], deltas);
                }
            }
        }
    }

    /// Ends the answer; `incomplete` if the model did not end it.
    pub fn finish(mut self, incomplete: bool, deltas: &mut Vec<Delta>) -> Calls {
        let cut = incomplete && self.in_call();
        let state = std::mem::replace(&mut self.state, State::Text);
        if !cut {
            self.leave(state, deltas);
        } else if self.mode == Mode::Streamed && matches!(state, State::Arguments(_)) {
            // Already given as it came, it stays unfinished.
            self.calls += 1;
        }
        let after_call = self.calls > 0 || cut;
        if after_call {
            self.content.drop_unsent();
        } else {
            self.content.flush(deltas);
        }
        Calls {
            made: self.calls,
            cut,
        }
    }

    fn open_call(&mut self, written: &str, deltas: &mut Vec<Delta>) {
        let written = unmark(written);
        let name = written.trim();
        if name.is_empty() {
            let text = format!("{}{written}{}", Tag::Calls.text(), Tag::Args.text());
            return self.content.push(&text, deltas);
        }
        let names = self.tools.iter().map(String::as_str);
        let name = offered(names, name).unwrap_or(name).to_owned();
        if self.mode == Mode::Streamed {
            self.start(name.clone(), deltas);
        }
        self.state = State::Arguments(Arguments {
            name,
            ..Arguments::default()
        });
    }

    fn start(&mut self, name: String, deltas: &mut Vec<Delta>) {
        self.content.open_call();
        deltas.push(Delta::ToolStart {
            index: self.calls,
            name,
        });
    }

    /// Gives what `state` still holds, as it ends.
    fn leave(&mut self, state: State, deltas: &mut Vec<Delta>) {
        match state {
            State::Reasoning | State::AfterThink | State::Text => {}
            State::Name(name) => {
                let text = format!("{}{name}", Tag::Calls.text());
                self.content.push(&text, deltas);
            }
            State::Arguments(mut arguments) => {
                if !arguments.begun {
                    arguments.unsent.push_str("{}");
                }
                if self.mode == Mode::Complete {
                    self.start(arguments.name, deltas);
                }
                give(self.calls, &mut arguments.unsent, deltas);
                self.calls += 1;
                self.content.close_call();
            }
        }
    }
}
