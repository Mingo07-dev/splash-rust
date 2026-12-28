//! Reads the tool calls out of an answer as it is written.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/output.py, StreamingToolCallProjector (Apache-2.0; see NOTICE).
//! Changes: the tagged format only; the arguments are a readable object by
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
            if self.mode == Mode::Streamed && !matches!(self.state, State::Name) {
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

    /// Closes what the model left open when it ended its answer.
    fn end_call(&mut self, deltas: &mut Vec<Delta>) {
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
            let opening = self.syntax.call_open;
            self.content.push(&format!("{opening}{written}"), deltas);
            return State::Content;
        }
        let call = Call::new(self.declared(name));
        if self.mode == Mode::Streamed {
            self.start(&call, deltas);
        }
        State::Arguments(call)
    }

    /// The tool's name that `name` means: itself, or the only one that
    /// differs from it in case.
    fn declared(&self, name: &str) -> String {
        let names = || self.tools.iter().map(|(declared, _)| declared);
        let folded = name.to_lowercase();
        let mut close = names().filter(|declared| declared.to_lowercase() == folded);
        match (close.next(), close.next()) {
            (Some(only), None) if names().all(|declared| declared != name) => only.clone(),
            _ => name.to_owned(),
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
        let parameter = Parameter::open(&mut call, name.trim_matches(NAME_SPACE), |name| {
            tool.and_then(|(_, signature)| signature.types(name))
        });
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
            Step::Go(State::Content)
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

/// Moves `arguments` into deltas of bounded length.
fn give(index: usize, arguments: &mut String, deltas: &mut Vec<Delta>) {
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
