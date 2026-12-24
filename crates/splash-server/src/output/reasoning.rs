//! Parts the reasoning from the answer.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/output.py (Apache-2.0; see NOTICE). Changes: Qwen4's tags only.

use super::Delta;
use super::tags::{CALL_OPEN, THINK_END, find_first, partial_start};

#[derive(Debug)]
enum State {
    Reasoning,
    /// The reasoning ended with its tag; newlines before the answer are not
    /// part of it.
    AfterThink,
    Answer,
}

#[derive(Debug)]
pub struct Reasoning {
    state: State,
    /// Tools are offered, so a call also ends the reasoning.
    calls: bool,
    pending: String,
}

impl Reasoning {
    pub fn new(thinking: bool, calls: bool) -> Reasoning {
        Reasoning {
            state: if thinking {
                State::Reasoning
            } else {
                State::Answer
            },
            calls,
            pending: String::new(),
        }
    }

    pub fn is_open(&self) -> bool {
        matches!(self.state, State::Reasoning)
    }

    /// Takes marked text; the deltas it gives are still marked.
    pub fn put(&mut self, text: &str, deltas: &mut Vec<Delta>) {
        self.pending.push_str(text);
        while !self.pending.is_empty() {
            match self.state {
                State::Reasoning => {
                    let markers: &[&str] = if self.calls {
                        &[THINK_END, CALL_OPEN]
                    } else {
                        &[THINK_END]
                    };
                    let Some((at, which)) = find_first(&self.pending, markers) else {
                        let held = partial_start(&self.pending, markers);
                        give(&mut self.pending, held, Delta::Reasoning, deltas);
                        return;
                    };
                    give(&mut self.pending, at, Delta::Reasoning, deltas);
                    // A call stays for the answer; the tag does not.
                    if markers[which] == THINK_END {
                        self.pending.drain(..THINK_END.len());
                        self.state = State::AfterThink;
                    } else {
                        self.state = State::Answer;
                    }
                }
                State::AfterThink => {
                    let answer = self.pending.trim_start_matches('\n').len();
                    self.pending.drain(..self.pending.len() - answer);
                    if answer > 0 {
                        self.state = State::Answer;
                    }
                }
                State::Answer => {
                    let all = self.pending.len();
                    give(&mut self.pending, all, Delta::Content, deltas);
                }
            }
        }
    }

    pub fn finish(&mut self, deltas: &mut Vec<Delta>) {
        let part = match self.state {
            State::Reasoning => Delta::Reasoning,
            State::AfterThink | State::Answer => Delta::Content,
        };
        let all = self.pending.len();
        give(&mut self.pending, all, part, deltas);
    }
}

/// Moves the first `length` bytes of `pending` into a delta.
fn give(pending: &mut String, length: usize, part: fn(String) -> Delta, deltas: &mut Vec<Delta>) {
    if length > 0 {
        deltas.push(part(pending.drain(..length).collect()));
    }
}
