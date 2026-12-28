//! Generated tokens read as text, reasoning and tool calls, as Qwen4 writes
//! them: [`Output`] takes the tokens' pieces and gives [`Delta`]s.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/output.py, chat_format.py and backend.py (Apache-2.0; see NOTICE).
//! Changes: Qwen4 only, without HTTP; a tag written as a token carries a mark
//! through the parsers, so that text spelling one stays text.

mod call;
mod content;
mod decode;
mod projector;
mod reasoning;
mod schema;
mod shape;
mod stop;
mod syntax;
mod tags;
mod values;

#[cfg(test)]
mod tests;

use serde_json::Value;

use decode::Decoder;
pub use decode::{Piece, Tag};
use projector::Projector;
use reasoning::Reasoning;
use stop::Stops;

/// A tool offered to the model.
#[derive(Debug, Clone)]
pub struct Tool {
    pub name: String,
    /// The JSON schema of its arguments.
    pub parameters: Value,
}

/// Where the prompt leaves the model: what its output begins with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Opening {
    /// Qwen4's reasoning, which a tag ends.
    Reasoning,
    /// Qwen4's answer.
    Answer,
    /// The header of a message: Muse Glimmer opens its reasoning itself.
    Header,
    /// The same, of a model whose reasoning is not to reach the client.
    HeaderUnseen,
    /// The text of Muse Glimmer's message to the user.
    Message,
}

/// How the model's output is to be read.
#[derive(Debug, Clone)]
pub enum Format {
    /// A text completion: nothing in it is markup.
    Text,
    /// A chat answer.
    Chat {
        /// The prompt opened the reasoning.
        thinking: bool,
        tools: Vec<Tool>,
    },
}

/// Whether the deltas reach the client as they come.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// A call's arguments are given as they are written, so one that is cut
    /// stays, unfinished.
    Streamed,
    /// A call is given whole once it ends, so one that is cut is not given.
    Complete,
}

/// The next piece of an answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    /// A call begins; `index` counts the calls of this answer from 0.
    ToolStart {
        index: usize,
        name: String,
    },
    /// More of the JSON object that holds a call's arguments.
    ToolArguments {
        index: usize,
        arguments: String,
    },
}

/// Why the generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    /// The model ended its answer, or a stop sequence matched.
    Stop,
    /// The token limit was reached.
    Length,
}

/// The end of an answer.
#[derive(Debug)]
pub struct Finished {
    /// What had not been given yet.
    pub deltas: Vec<Delta>,
    /// The answer ends by calling tools.
    pub called: bool,
    /// A call was cut in the middle.
    pub cut: bool,
    /// A stop sequence matched.
    pub stopped: bool,
}

/// Reads one answer.
#[derive(Debug)]
pub struct Output {
    decoder: Decoder,
    stops: Stops,
    /// Absent for a text completion.
    chat: Option<(Reasoning, Projector)>,
}

impl Output {
    pub fn new(format: Format, mode: Mode, stops: Vec<String>) -> Output {
        let chat = match format {
            Format::Text => None,
            Format::Chat { thinking, tools } => {
                let splitter = Reasoning::new(thinking, !tools.is_empty());
                Some((splitter, Projector::new(&syntax::QWEN4, tools, mode)))
            }
        };
        Output {
            decoder: Decoder::default(),
            stops: Stops::new(stops),
            chat,
        }
    }

    /// Takes the next token. Special tokens other than the [`Tag`]s are not
    /// to be passed. Nothing follows a stop sequence.
    pub fn push(&mut self, piece: Piece<'_>) -> Vec<Delta> {
        let mut deltas = Vec::new();
        if !self.stopped() {
            let mut text = String::new();
            self.decoder.push(piece, &mut text);
            let passed = self.stops.push(&text);
            self.read(&passed, &mut deltas);
        }
        deltas
    }

    /// A stop sequence matched: the generation is to end.
    pub fn stopped(&self) -> bool {
        self.stops.matched()
    }

    /// Whether what was read so far ends inside the reasoning.
    pub fn in_reasoning(&self) -> bool {
        let splitter = self.chat.as_ref().map(|(splitter, _)| splitter);
        splitter.is_some_and(Reasoning::is_open)
    }

    pub fn finish(mut self, end: End) -> Finished {
        let mut deltas = Vec::new();
        let stopped = self.stopped();
        let held = self.stops.finish();
        self.read(&held, &mut deltas);
        let (mut called, mut cut) = (false, false);
        if let Some((mut splitter, mut projector)) = self.chat {
            let mut parts = Vec::new();
            splitter.finish(&mut parts);
            project(&mut projector, parts, &mut deltas);
            let length = end == End::Length;
            let incomplete = length || (stopped && projector.in_call());
            let calls = projector.finish(incomplete, &mut deltas);
            called = calls.made > 0 && !calls.cut && !length;
            cut = calls.cut;
        }
        Finished {
            deltas,
            called,
            cut,
            stopped,
        }
    }

    /// Parses text that no stop sequence can cut any more.
    fn read(&mut self, text: &str, deltas: &mut Vec<Delta>) {
        match &mut self.chat {
            Some((splitter, projector)) => {
                let mut parts = Vec::new();
                splitter.put(text, &mut parts);
                project(projector, parts, deltas);
            }
            None if !text.is_empty() => deltas.push(Delta::Content(tags::unmark(text))),
            None => {}
        }
    }
}

/// Passes the splitter's reasoning on and reads its content for calls.
fn project(projector: &mut Projector, parts: Vec<Delta>, deltas: &mut Vec<Delta>) {
    for part in parts {
        match part {
            Delta::Content(text) => projector.put(&text, deltas),
            Delta::Reasoning(text) => deltas.push(Delta::Reasoning(tags::unmark(&text))),
            call => deltas.push(call),
        }
    }
}
