//! Reads the tool calls out of an answer as it is written.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee) and 1.9.1-m1.1
//! (353ce8f3), server/output.py, StreamingToolCallProjector (Apache-2.0; see
//! NOTICE). Changes: the tagged formats only; the arguments are a readable object by
//! construction, so no call is rejected.

use super::call::{Call, Parameter};
use super::content::Content;
use super::schema::Signature;
use super::syntax::Syntax;
use super::tags::{find_first, partial_start};
use super::{Delta, Mode, Tool};

/// The longest function or parameter name, in characters.
const MAX_NAME_LENGTH: usize = 256;
/// The longest piece of arguments in one delta, in bytes.
const MAX_ARGUMENTS_PIECE: usize = 16 * 1024;
const NAME_SPACE: [char; 4] = [' ', '\t', '\n', '\r'];

#[derive(Debug, Default)]
enum State {
    #[default]
    Content,
    /// The function's name.
    Name,
    /// After the name, as written, of a function that was not offered, where
    /// [`Syntax::block_open`] may follow.
    Unopened(String),
    /// Between the parameters of a call.
    Arguments(Call),
    /// A parameter's name.
    Parameter(Call),
    Value(Call, Parameter),
    /// After the arguments, where the call's own close may follow.
    Closing,
}

/// The state a step leaves, and whether it can go on with the text left.
enum Step {
    Go(State),
    Wait(State),
}

/// The calls of an answer.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Calls {
    /// The calls given to the client, a cut one included.
    pub made: usize,
    pub cut: bool,
}

#[derive(Debug)]
pub struct Projector {
    syntax: &'static Syntax,
    tools: Vec<(String, Signature)>,
    mode: Mode,
    state: State,
    pending: String,
    content: Content,
    calls: usize,
}

impl Projector {
    pub fn new(syntax: &'static Syntax, tools: Vec<Tool>, mode: Mode) -> Projector {
        let content = Content::new(!tools.is_empty());
        let tools = tools
            .into_iter()
            .map(|tool| (tool.name, Signature::read(&tool.parameters)));
        Projector {
            syntax,
            tools: tools.collect(),
            mode,
            state: State::Content,
            pending: String::new(),
            content,
            calls: 0,
        }
    }

    pub fn put(&mut self, text: &str, deltas: &mut Vec<Delta>) {
        self.pending.push_str(text);
        loop {
            let state = std::mem::take(&mut self.state);
            match self.step(state, deltas) {
                Step::Go(state) => self.state = state,
                Step::Wait(state) => {
                    self.state = state;
                    break;
                }
            }
        }
        self.give_arguments(deltas);
    }

    /// The text ends inside a call.
    pub fn in_call(&self) -> bool {
        !matches!(self.state, State::Content | State::Closing)
    }

    /// The text ends inside the value of a parameter, which may hold any tag.
    pub fn in_value(&self) -> bool {
        matches!(self.state, State::Value(..))
    }

    /// The bytes held until more text tells what they are.
    #[cfg(test)]
    pub fn held(&self) -> usize {
        self.pending.len()
    }

    /// Ends the answer; `incomplete` if the model did not end it.
    pub fn finish(&mut self, incomplete: bool, deltas: &mut Vec<Delta>) -> Calls {
        let cut = incomplete && self.in_call();
        if cut {
            // A call already given as it came stays, unfinished.
            let given = !matches!(self.state, State::Name | State::Unopened(_));
            if self.mode == Mode::Streamed && given {
                self.calls += 1;
            }
            self.pending.clear();
            self.state = State::Content;
        } else {
            self.end_call(deltas);
        }
        let partial = incomplete
            && self
                .text_markers()
                .iter()
                .any(|marker| marker.starts_with(&self.pending));
        let after_call = self.calls > 0 || cut;
        if !self.pending.is_empty() && !partial {
            self.content.hold(&self.pending);
        } else if after_call {
            self.content.drop_unsent();
        }
        self.pending.clear();
        if !(after_call && incomplete) {
            self.content.flush(deltas);
        }
        Calls {
            made: self.calls,
            cut,
        }
    }

    /// Closes the call the model left open when it ended its message.
    pub fn end_call(&mut self, deltas: &mut Vec<Delta>) {
        if matches!(self.state, State::Name) {
            let name = std::mem::take(&mut self.pending);
            self.state = self.begin_call(&name, deltas);
        }
        let call = match std::mem::take(&mut self.state) {
            State::Content => return,
            State::Arguments(call) | State::Parameter(call) => Some(call),
            State::Value(mut call, parameter) => {
                parameter.close(&mut call);
                Some(call)
            }
            State::Unopened(name) => {
                let written = name + &std::mem::take(&mut self.pending);
                return self.not_a_call(&written, deltas);
            }
            State::Name | State::Closing => None,
        };
        self.pending.clear();
        if let Some(call) = call {
            self.finish_call(call, deltas);
        }
    }

    fn step(&mut self, state: State, deltas: &mut Vec<Delta>) -> Step {
        match state {
            State::Content => self.read_text(deltas),
            State::Name => match self.take_name(self.syntax.name_end) {
                // What ends it stays: a rejected call is given back whole.
                Some(name) => Step::Go(self.begin_call(&name, deltas)),
                None => Step::Wait(State::Name),
            },
            State::Unopened(name) => self.read_opening(name, deltas),
            State::Arguments(call) => self.read_arguments(call, deltas),
            State::Parameter(call) => self.read_parameter(call),
            State::Value(call, parameter) => self.read_value(call, parameter),
            State::Closing => self.read_closing(),
        }
    }

    fn text_markers(&self) -> &'static [&'static str] {
        self.syntax.text_markers[usize::from(self.tools.is_empty())]
    }

    fn read_text(&mut self, deltas: &mut Vec<Delta>) -> Step {
        let markers = self.text_markers();
        let Some((at, which)) = find_first(&self.pending, markers) else {
            let held = partial_start(&self.pending, markers);
            self.content.push(&self.pending[..held], deltas);
            self.pending.drain(..held);
            return Step::Wait(State::Content);
        };
        self.content.push(&self.pending[..at], deltas);
        self.pending.drain(..at + markers[which].len());
        // A `</think>` the answer should not hold is dropped.
        Step::Go(if markers[which] == self.syntax.call_open {
            State::Name
        } else {
            State::Content
        })
    }

    /// Takes the text before the next `end` once it is there; nothing, and no
    /// text, if it is too long for a name.
    fn take_name(&mut self, end: &str) -> Option<String> {
        let at = self.pending.find(end);
        match at.filter(|&at| self.pending[..at].chars().count() <= MAX_NAME_LENGTH) {
            Some(at) => Some(self.pending.drain(..at).collect()),
            None => {
                let longest = MAX_NAME_LENGTH + end.len() - 1;
                let long = self.pending.chars().nth(longest).is_some();
                long.then(String::new)
            }
        }
    }

    fn begin_call(&mut self, written: &str, deltas: &mut Vec<Delta>) -> State {
        let name = written.trim_matches(NAME_SPACE);
        let valid = !name.is_empty()
            && name.chars().count() <= MAX_NAME_LENGTH
            && !name.contains(['<', '>', '\n', '\r']);
        if !valid {
            self.not_a_call(written, deltas);
            return State::Content;
        }
        let names = self.tools.iter().map(|(declared, _)| declared.as_str());
        match offered(names, name) {
            Some(offered) => self.open_call(offered.to_owned(), deltas),
            None if self.syntax.block_open.is_empty() => self.open_call(name.to_owned(), deltas),
            None => State::Unopened(written.to_owned()),
        }
    }

    fn open_call(&mut self, name: String, deltas: &mut Vec<Delta>) -> State {
        let call = Call::new(name);
        if self.mode == Mode::Streamed {
            self.start(&call, deltas);
        }
        State::Arguments(call)
    }

    /// Gives back what looked like the opening of a call.
    fn not_a_call(&mut self, written: &str, deltas: &mut Vec<Delta>) {
        let opening = self.syntax.call_open;
        self.content.push(&format!("{opening}{written}"), deltas);
    }

    fn read_opening(&mut self, written: String, deltas: &mut Vec<Delta>) -> Step {
        let open = self.syntax.block_open;
        if self.pending.starts_with(open) {
            let name = written.trim_matches(NAME_SPACE).to_owned();
            Step::Go(self.open_call(name, deltas))
        } else if open.starts_with(&self.pending) {
            Step::Wait(State::Unopened(written))
        } else {
            self.not_a_call(&written, deltas);
            Step::Go(State::Content)
        }
    }

    fn read_arguments(&mut self, call: Call, deltas: &mut Vec<Delta>) -> Step {
        let tags = self.syntax.call_tags;
        let Some((at, which)) = find_first(&self.pending, tags) else {
            let held = partial_start(&self.pending, tags);
            self.pending.drain(..held);
            return Step::Wait(State::Arguments(call));
        };
        let tag = tags[which];
        self.pending.drain(..at + tag.len());
        if tag == self.syntax.parameter_open {
            return Step::Go(State::Parameter(call));
        }
        self.finish_call(call, deltas);
        Step::Go(if tag == self.syntax.call_close {
            State::Content
        } else {
            State::Closing
        })
    }

    fn read_parameter(&mut self, mut call: Call) -> Step {
        let end = self.syntax.parameter_named;
        let Some(name) = self.take_name(end) else {
            return Step::Wait(State::Parameter(call));
        };
        if self.pending.starts_with(end) {
            self.pending.drain(..end.len());
        }
        let tool = self.tools.iter().find(|(tool, _)| *tool == call.name);
        let types = |name: &str| tool.and_then(|(_, signature)| signature.types(name));
        let name = name.trim_matches(NAME_SPACE);
        let name = if self.syntax.escapes_names {
            unescape(name)
        } else {
            name.to_owned()
        };
        let parameter = Parameter::open(&mut call, name, self.syntax.value_lead, types);
        Step::Go(State::Value(call, parameter))
    }

    fn read_value(&mut self, mut call: Call, mut parameter: Parameter) -> Step {
        let ends = self.syntax.value_ends;
        let Some((at, which)) = find_first(&self.pending, ends) else {
            let held = partial_start(&self.pending, ends);
            parameter.put(&mut call, &self.pending[..held]);
            self.pending.drain(..held);
            return Step::Wait(State::Value(call, parameter));
        };
        parameter.put(&mut call, &self.pending[..at]);
        parameter.close(&mut call);
        self.pending.drain(..at + self.syntax.close_of(ends[which]));
        Step::Go(State::Arguments(call))
    }

    fn read_closing(&mut self) -> Step {
        let rest = self.pending.trim_start_matches(NAME_SPACE);
        let close = self.syntax.call_close;
        if rest.starts_with(close) {
            let end = self.pending.len() - rest.len() + close.len();
            self.pending.drain(..end);
            Step::Go(if self.syntax.is_message {
                State::Closing
            } else {
                State::Content
            })
        } else if close.starts_with(rest) {
            Step::Wait(State::Closing)
        } else {
            Step::Go(State::Content)
        }
    }

    fn start(&mut self, call: &Call, deltas: &mut Vec<Delta>) {
        self.content.open_call();
        deltas.push(Delta::ToolStart {
            index: self.calls,
            name: call.name.clone(),
        });
    }

    fn finish_call(&mut self, mut call: Call, deltas: &mut Vec<Delta>) {
        call.unsent.push('}');
        if self.mode == Mode::Complete {
            self.start(&call, deltas);
        }
        give(self.calls, &mut call.unsent, deltas);
        self.calls += 1;
        self.content.close_call();
    }

    /// Gives the arguments written so far, if they are to come as written.
    fn give_arguments(&mut self, deltas: &mut Vec<Delta>) {
        if self.mode != Mode::Streamed {
            return;
        }
        if let State::Arguments(call) | State::Parameter(call) | State::Value(call, _) =
            &mut self.state
        {
            give(self.calls, &mut call.unsent, deltas);
        }
    }
}

/// The one of the offered functions' `names` that `name` means: the same, or
/// the only one that differs from it in case.
pub fn offered<'a>(names: impl Iterator<Item = &'a str> + Clone, name: &str) -> Option<&'a str> {
    let folded = name.to_lowercase();
    let mut close = names
        .clone()
        .filter(|declared| declared.to_lowercase() == folded);
    match (close.next(), close.next()) {
        (Some(only), None) => Some(only),
        _ => names.into_iter().find(|declared| *declared == name),
    }
}

/// `name` without the escapes of XML.
fn unescape(name: &str) -> String {
    let escapes = [
        ("&quot;", "\""),
        ("&#39;", "'"),
        ("&lt;", "<"),
        ("&gt;", ">"),
    ];
    let name = escapes
        .into_iter()
        .fold(name.to_owned(), |name, (escape, character)| {
            name.replace(escape, character)
        });
    // Last, or it would make escapes of its own.
    name.replace("&amp;", "&")
}

/// Moves `arguments` into deltas of bounded length.
pub fn give(index: usize, arguments: &mut String, deltas: &mut Vec<Delta>) {
    while !arguments.is_empty() {
        let mut end = arguments.len().min(MAX_ARGUMENTS_PIECE);
        while !arguments.is_char_boundary(end) {
            end -= 1;
        }
        deltas.push(Delta::ToolArguments {
            index,
            arguments: arguments.drain(..end).collect(),
        });
    }
}
