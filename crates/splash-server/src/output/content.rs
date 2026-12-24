//! The answer's text around its calls: white space alone, before the first
//! call or after one, is text only if more text follows it.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/output.py (Apache-2.0; see NOTICE).

use super::Delta;
use super::tags::unmark;

#[derive(Debug)]
pub struct Content {
    text: String,
    sent: usize,
    visible: bool,
}

impl Content {
    /// With `hold_space`, leading white space waits for text.
    pub fn new(hold_space: bool) -> Content {
        Content {
            text: String::new(),
            sent: 0,
            visible: !hold_space,
        }
    }

    pub fn push(&mut self, text: &str, deltas: &mut Vec<Delta>) {
        self.text.push_str(text);
        self.visible |= !text.trim().is_empty();
        if self.visible {
            self.flush(deltas);
        }
    }

    pub fn flush(&mut self, deltas: &mut Vec<Delta>) {
        if self.sent < self.text.len() {
            deltas.push(Delta::Content(unmark(&self.text[self.sent..])));
            self.sent = self.text.len();
        }
    }

    /// A call begins: white space with nothing sent before it is no text.
    pub fn open_call(&mut self) {
        if self.sent == 0 {
            self.text.clear();
        }
    }

    /// A call ended.
    pub fn close_call(&mut self) {
        self.visible = false;
    }

    /// Appends the last text without giving it.
    pub fn hold(&mut self, text: &str) {
        self.text.push_str(text);
    }

    pub fn drop_unsent(&mut self) {
        self.text.truncate(self.sent);
    }
}
