//! Generated tokens read as text, reasoning and tool calls, as each family
//! writes them: [`Output`] takes the tokens' pieces and gives [`Delta`]s.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee) and 1.9.1-m1.1
//! (353ce8f3), server/output.py, chat_format.py and backend.py (Apache-2.0; see
//! NOTICE). Changes: Qwen4, Muse Glimmer and NemoChonk only, without HTTP; a tag written
//! as a token carries a mark through the parsers, so that text spelling one
//! stays text.

mod bracketed;
mod call;
mod content;
mod decode;
mod messages;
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

use bracketed::Bracketed;
use decode::Decoder;
pub use decode::{Piece, Tag};
use messages::Messages;
use projector::{Calls, Projector};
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
    /// NemoChonk's reasoning, or its answer.
    Bracketed { thinking: bool },
}

/// How the model's output is to be read.
#[derive(Debug, Clone)]
pub enum Format {
    /// A text completion: nothing in it is markup.
    Text,
    /// A chat answer.
    Chat { opening: Opening, tools: Vec<Tool> },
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

/// What parts the reasoning and the calls from the text.
#[derive(Debug)]
enum Markup {
    /// A text completion's: nothing.
    None,
    /// Qwen4's: tags in one text.
    Tags(Reasoning, Projector),
    /// Muse Glimmer's.
    Messages(Messages),
    /// NemoChonk's.
    Bracketed(Bracketed),
}

/// Reads one answer.
#[derive(Debug)]
pub struct Output {
    decoder: Decoder,
    stops: Stops,
    markup: Markup,
}

impl Output {
    pub fn new(format: Format, mode: Mode, stops: Vec<String>) -> Output {
        let markup = match format {
            Format::Text => Markup::None,
            Format::Chat { opening, tools } => match opening {
                Opening::Reasoning | Opening::Answer => {
                    let thinking = opening == Opening::Reasoning;
                    let splitter = Reasoning::new(thinking, !tools.is_empty());
                    Markup::Tags(splitter, Projector::new(&syntax::QWEN4, tools, mode))
                }
                Opening::Header | Opening::HeaderUnseen | Opening::Message => {
                    let projector = Projector::new(&syntax::GLIMMER, tools, mode);
                    Markup::Messages(Messages::new(opening, projector))
                }
                Opening::Bracketed { thinking } => {
                    Markup::Bracketed(Bracketed::new(thinking, tools, mode))
                }
            },
        };
        Output {
            decoder: Decoder::default(),
            stops: Stops::new(stops),
            markup,
        }
    }

    /// Takes the next token. Special tokens other than the [`Tag`]s are not
    /// to be passed. Nothing follows a stop sequence.
    pub fn push(&mut self, piece: Piece<'_>) -> Vec<Delta> {
        let mut deltas = Vec::new();
        if self.stopped() {
            return deltas;
        }
        match (&self.markup, piece) {
            (Markup::None, Piece::Tag(tag)) if tag.is_control() => {}
            (Markup::Messages(messages), Piece::Tag(tag)) if messages.frames(tag) => {
                self.frame(tag, &mut deltas);
            }
            (Markup::Bracketed(answer), Piece::Tag(tag)) if answer.frames(tag) => {
                self.frame(tag, &mut deltas);
            }
            _ => {
                let mut text = String::new();
                self.decoder.push(piece, &mut text);
                self.search(&text, &mut deltas);
            }
        }
        deltas
    }

    /// A stop sequence matched: the generation is to end.
    pub fn stopped(&self) -> bool {
        self.stops.matched()
    }

    /// Whether what was read so far ends inside the reasoning.
    pub fn in_reasoning(&self) -> bool {
        match &self.markup {
            Markup::None => false,
            Markup::Tags(splitter, _) => splitter.is_open(),
            Markup::Messages(messages) => messages.in_reasoning(),
            Markup::Bracketed(answer) => answer.in_reasoning(),
        }
    }

    pub fn finish(mut self, end: End) -> Finished {
        let mut deltas = Vec::new();
        let stopped = self.stopped();
        let held = self.stops.finish();
        self.read(&held, &mut deltas);
        let length = end == End::Length;
        let calls = match self.markup {
            Markup::None => Calls::default(),
            Markup::Tags(mut splitter, mut projector) => {
                let mut parts = Vec::new();
                splitter.finish(&mut parts);
                project(&mut projector, parts, &mut deltas);
                let incomplete = length || (stopped && projector.in_call());
                projector.finish(incomplete, &mut deltas)
            }
            Markup::Messages(messages) => {
                let incomplete = length || (stopped && messages.in_call());
                messages.finish(incomplete, &mut deltas)
            }
            Markup::Bracketed(answer) => {
                let incomplete = length || (stopped && answer.in_call());
                answer.finish(incomplete, &mut deltas)
            }
        };
        Finished {
            deltas,
            called: calls.made > 0 && !calls.cut && !length,
            cut: calls.cut,
            stopped,
        }
    }

    /// A tag that parts the answer: no stop goes on past it.
    fn frame(&mut self, tag: Tag, deltas: &mut Vec<Delta>) {
        let mut text = String::new();
        self.decoder.end_run(&mut text);
        self.search(&text, deltas);
        if self.stopped() {
            return;
        }
        let held = self.stops.finish();
        self.read(&held, deltas);
        match &mut self.markup {
            Markup::Messages(messages) => messages.frame(tag, deltas),
            Markup::Bracketed(answer) => answer.frame(tag, deltas),
            Markup::None | Markup::Tags(..) => {}
        }
    }

    /// Looks for the stop sequences in text the client reads, and parses what
    /// none can cut.
    fn search(&mut self, text: &str, deltas: &mut Vec<Delta>) {
        match &self.markup {
            Markup::Messages(messages) if !messages.is_seen() => self.read(text, deltas),
            _ => {
                let passed = self.stops.push(text);
                self.read(&passed, deltas);
            }
        }
    }

    /// Parses text that no stop sequence can cut any more.
    fn read(&mut self, text: &str, deltas: &mut Vec<Delta>) {
        match &mut self.markup {
            Markup::Tags(splitter, projector) => {
                let mut parts = Vec::new();
                splitter.put(text, &mut parts);
                project(projector, parts, deltas);
            }
            Markup::Messages(messages) => messages.put(text, deltas),
            Markup::Bracketed(answer) => answer.put(text, deltas),
            Markup::None if !text.is_empty() => deltas.push(Delta::Content(tags::unmark(text))),
            Markup::None => {}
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
