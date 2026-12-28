//! Reads Muse Glimmer's answer: messages, each to whom its header names.
//!
//! A call is one to a function, whose header and text the projector reads.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! server/output.py, ReasoningSplitter (Apache-2.0; see NOTICE). Changes: this
//! format only; a message is told by its tokens, not looked for in the text.

use super::decode::Tag;
use super::projector::{Calls, Projector};
use super::tags::{MESSAGE, START, unmark};
use super::{Delta, Opening};

/// What the prompt wrote of the first message's header.
const BEGUN: &str = "assistant";
/// What a header holds before the recipient.
const TO: &str = "assistant to=";
const TO_ITSELF: &str = "assistant to=self";
/// Of an answer, and of what is said beside calls.
const TO_THE_USER: [&str; 2] = ["assistant to=user", "assistant to=commentary"];
/// The longest header, in characters: a tool's name has at most 256.
const LONGEST_HEADER: usize = TO.len() + 256;
/// Sets the texts of two messages apart in the one text a client reads.
const BREAK: &str = "\n\n";

#[derive(Debug)]
enum State {
    /// Between `<|start|>` and `<|message|>`: what came of it.
    Header(String),
    /// A message to the model itself.
    Reasoning,
    /// A message to the user, or text that no header opened.
    Text,
    /// A message to anyone else.
    Other,
}

#[derive(Debug)]
pub struct Messages {
    state: State,
    /// The reasoning is not for the client.
    unseen: bool,
    projector: Projector,
    /// A message to the user had text.
    said: bool,
    /// The next text is another message's than the one before it.
    apart: bool,
}

impl Messages {
    pub fn new(opening: Opening, projector: Projector) -> Messages {
        Messages {
            state: match opening {
                Opening::Message => State::Text,
                _ => State::Header(BEGUN.to_owned()),
            },
            unseen: opening == Opening::HeaderUnseen,
            projector,
            said: false,
            apart: false,
        }
    }

    pub fn in_reasoning(&self) -> bool {
        matches!(self.state, State::Reasoning)
    }

    pub fn in_call(&self) -> bool {
        self.projector.in_call()
    }

    /// Whether the client reads the text that comes now.
    pub fn is_seen(&self) -> bool {
        match self.state {
            State::Header(_) => false,
            State::Reasoning => !self.unseen,
            State::Text | State::Other => true,
        }
    }

    /// Whether `tag` parts messages here; if not it is text.
    pub fn frames(&self, tag: Tag) -> bool {
        match tag {
            Tag::Eom => true,
            Tag::Start => !self.projector.in_value(),
            Tag::Message => matches!(self.state, State::Header(_)),
            _ => false,
        }
    }

    /// Takes a tag that [`Messages::frames`].
    pub fn frame(&mut self, tag: Tag, deltas: &mut Vec<Delta>) {
        match (tag, std::mem::replace(&mut self.state, State::Text)) {
            (Tag::Message, State::Header(header)) => self.open(&header, deltas),
            (_, state) => {
                if let State::Header(header) = state {
                    self.leave_unopened(&header, deltas);
                }
                self.projector.end_call(deltas);
                if tag == Tag::Start {
                    self.state = State::Header(String::new());
                }
            }
        }
    }

    /// Takes marked text.
    pub fn put(&mut self, text: &str, deltas: &mut Vec<Delta>) {
        if text.is_empty() {
            return;
        }
        match &mut self.state {
            State::Header(header) => {
                header.push_str(text);
                if header.chars().count() > LONGEST_HEADER {
                    let header = std::mem::take(header);
                    self.state = State::Other;
                    self.projector.put(&format!("{START}{header}"), deltas);
                }
            }
            State::Reasoning if self.unseen => {}
            State::Reasoning => deltas.push(Delta::Reasoning(unmark(text))),
            State::Text => {
                if std::mem::take(&mut self.apart) {
                    self.projector.put(BREAK, deltas);
                }
                self.said = true;
                self.projector.put(text, deltas);
            }
            State::Other => self.projector.put(text, deltas),
        }
    }

    pub fn finish(mut self, incomplete: bool, deltas: &mut Vec<Delta>) -> Calls {
        if let State::Header(header) = &mut self.state {
            let header = std::mem::take(header);
            self.leave_unopened(&header, deltas);
        }
        self.projector.finish(incomplete, deltas)
    }

    /// The message under `header` begins.
    fn open(&mut self, header: &str, deltas: &mut Vec<Delta>) {
        self.state = if header == TO_ITSELF {
            State::Reasoning
        } else if TO_THE_USER.contains(&header) {
            self.apart = self.said;
            State::Text
        } else {
            // A call, or what the model wrote.
            let opened = format!("{START}{header}{MESSAGE}");
            self.projector.put(&opened, deltas);
            State::Other
        };
    }

    /// `header` ends before its message opens: it is text, unless it may only
    /// have been cut before it named anyone.
    fn leave_unopened(&mut self, header: &str, deltas: &mut Vec<Delta>) {
        let mut known = TO_THE_USER.into_iter().chain([TO_ITSELF]);
        let nameless = header
            .strip_prefix(TO)
            .is_some_and(|to| to.trim().is_empty());
        if !nameless && !known.any(|known| known.starts_with(header)) {
            self.projector.put(&format!("{START}{header}"), deltas);
        }
    }
}
