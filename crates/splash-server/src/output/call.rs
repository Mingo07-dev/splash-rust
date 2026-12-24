//! One call as it is read, and the JSON its parameters are written as.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/output.py (Apache-2.0; see NOTICE).

use std::collections::HashSet;

use serde_json::Value;

use super::schema::{JsonType, Types};
use super::tags::unmark;
use super::values::{convert, dumps};

#[derive(Debug)]
pub struct Call {
    pub name: String,
    /// The arguments written and not yet given.
    pub unsent: String,
    seen: HashSet<String>,
    written: usize,
}

impl Call {
    pub fn new(name: String) -> Call {
        Call {
            name,
            unsent: "{".to_owned(),
            seen: HashSet::new(),
            written: 0,
        }
    }

    /// Writes what comes before the next value.
    fn key(&mut self, name: &str) {
        if self.written > 0 {
            self.unsent.push(',');
        }
        self.written += 1;
        self.unsent.push_str(&dumps(&Value::from(name)));
        self.unsent.push(':');
    }
}

/// What becomes of a parameter's value.
#[derive(Debug)]
enum Sink {
    /// A repeated or nameless parameter.
    Dropped,
    /// A string, written as it comes.
    Streamed,
    /// Collected, to be read as one of its types once whole.
    Collected(String, Types),
}

#[derive(Debug)]
pub struct Parameter {
    name: String,
    sink: Sink,
    /// The newline after the parameter's tag has been passed.
    started: bool,
}

impl Parameter {
    /// `name` as written, of the types its schema gives it, none if any.
    pub fn open(call: &mut Call, name: &str, types: impl Fn(&str) -> Option<Types>) -> Parameter {
        let name = name.to_owned();
        let kept = call.seen.insert(name.clone()) && !name.is_empty();
        let text_only = Types::of([JsonType::String]);
        let sink = match types(&name) {
            _ if !kept => Sink::Dropped,
            Some(types) if !types.is_empty() && types != text_only => {
                Sink::Collected(String::new(), types)
            }
            _ => {
                call.key(&name);
                call.unsent.push('"');
                Sink::Streamed
            }
        };
        Parameter {
            name,
            sink,
            started: false,
        }
    }

    pub fn put(&mut self, call: &mut Call, text: &str) {
        let mut text = unmark(text);
        if !self.started && !text.is_empty() {
            self.started = true;
            if text.starts_with('\n') {
                text.remove(0);
            }
        }
        match &mut self.sink {
            Sink::Dropped => {}
            Sink::Streamed => {
                let quoted = dumps(&Value::from(text));
                call.unsent.push_str(&quoted[1..quoted.len() - 1]);
            }
            Sink::Collected(value, _) => value.push_str(&text),
        }
    }

    pub fn close(self, call: &mut Call) {
        match self.sink {
            Sink::Dropped => {}
            Sink::Streamed => call.unsent.push('"'),
            Sink::Collected(value, types) => {
                call.key(&self.name);
                call.unsent.push_str(&dumps(&convert(&value, types)));
            }
        }
    }
}
