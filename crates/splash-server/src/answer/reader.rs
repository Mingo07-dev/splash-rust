//! Reads the tokens of one answer.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/backend.py, CallbackStreamer (Apache-2.0; see NOTICE). Changes: the
//! reasoning's tokens are counted as they come.

use crate::chat::Chat;
use crate::output::{Delta, End, Finished, Format, Mode, Opening, Output, Piece, Tag};

pub(crate) struct Reader<'a> {
    chat: &'a Chat,
    output: Output,
    reasoning: ReasoningCount,
}

/// What some tokens added to an answer.
pub(crate) struct Read {
    pub deltas: Vec<Delta>,
    /// The tokens that are part of the answer: those after a stop sequence
    /// are not.
    pub tokens: u32,
}

impl<'a> Reader<'a> {
    pub fn new(chat: &'a Chat, format: Format, mode: Mode, stops: Vec<String>) -> Self {
        let opening = match format {
            Format::Text => Opening::Answer,
            Format::Chat { opening, .. } => opening,
        };
        Self {
            chat,
            output: Output::new(format, mode, stops),
            reasoning: ReasoningCount::new(opening),
        }
    }

    pub fn read(&mut self, tokens: &[u32]) -> Read {
        let mut read = Read {
            deltas: Vec::new(),
            tokens: 0,
        };
        for &token in tokens {
            if self.stopped() {
                break;
            }
            let tag = self.chat.tag(token);
            read.deltas.extend(match tag {
                Some(tag) => self.output.push(Piece::Tag(tag)),
                None => {
                    let bytes = self.chat.text_bytes(token);
                    self.output.push(Piece::Bytes(&bytes))
                }
            });
            read.tokens += 1;
            self.reasoning.add(tag, self.output.in_reasoning());
        }
        read
    }

    /// A stop sequence ended the answer.
    pub fn stopped(&self) -> bool {
        self.output.stopped()
    }

    pub fn reasoning_tokens(&self) -> u32 {
        self.reasoning.tokens
    }

    pub fn finish(self, end: End) -> Finished {
        self.output.finish(end)
    }
}

/// Counts the tokens of the reasoning, without those that open and end it.
#[derive(Debug, Default)]
struct ReasoningCount {
    /// It may come at any place, not only as one opening part.
    returns: bool,
    open: bool,
    tokens: u32,
    /// Those before the last `<tool_call>`. Whether it ends the reasoning is
    /// known only from the text after it.
    before_call: u32,
}

impl ReasoningCount {
    fn new(opening: Opening) -> Self {
        Self {
            returns: !matches!(opening, Opening::Reasoning | Opening::Answer),
            open: matches!(
                opening,
                Opening::Reasoning | Opening::Bracketed { thinking: true }
            ),
            ..Self::default()
        }
    }

    /// Takes the next token; `goes_on` says whether the text up to it is still
    /// reasoning.
    fn add(&mut self, tag: Option<Tag>, goes_on: bool) {
        if self.returns {
            self.tokens += u32::from(self.open && goes_on);
            self.open = goes_on;
            return;
        }
        if !self.open {
            return;
        }
        match tag {
            Some(Tag::ThinkEnd) => self.open = false,
            _ if !goes_on => {
                self.open = false;
                self.tokens = self.before_call;
            }
            _ => {
                if tag == Some(Tag::ToolCall) {
                    self.before_call = self.tokens;
                }
                self.tokens += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    //! Cases of paperniuk/splash 1.8.2-m1 (9fbac1ee),
    //! dev/tests/server/test_native_backend.py (Apache-2.0; see NOTICE).

    use serde_json::json;

    use super::*;
    use crate::chat::ChatFormat;
    use crate::output::Tool;
    use crate::tiny;

    /// The reasoning's tokens in `text`, whose tags are tokens.
    fn counted(text: &str, thinking: bool, tools: bool) -> u32 {
        let chat = Chat::new(ChatFormat::Qwen4, tiny::tokenizer(), tiny::template());
        let tool = Tool {
            name: "f".to_owned(),
            parameters: json!({}),
        };
        let format = Format::Chat {
            opening: if thinking {
                Opening::Reasoning
            } else {
                Opening::Answer
            },
            tools: tools.then_some(tool).into_iter().collect(),
        };
        let mut reader = Reader::new(&chat, format, Mode::Complete, Vec::new());
        reader.read(&chat.tokenize(text));
        reader.reasoning_tokens()
    }

    #[test]
    fn reasoning_ends_at_its_tag_or_where_a_call_opens() {
        for (text, tools, expected) in [
            ("ab</think>a", false, 2),
            ("a<tool_call>\n<function=</think>", false, 13),
            ("a<tool_call>\n<function=</think>", true, 1),
            ("a<tool_call>b</think>", true, 3),
            ("a<tool_call><tool_call>\n<function=f>", true, 2),
            ("a<tool_call>\n<function=", true, 1),
            ("ab", true, 2),
            ("ab<|im_end|>", true, 3),
        ] {
            assert_eq!(counted(text, true, tools), expected, "{text} {tools}");
            assert_eq!(counted(text, false, tools), 0, "{text} {tools}");
        }
    }

    #[test]
    fn muse_glimmers_reasoning_is_its_messages_to_itself() {
        let chat = Chat::new(
            ChatFormat::Glimmer,
            tiny::glimmer_tokenizer(),
            tiny::glimmer_template(),
        );
        for (text, expected) in [
            (
                " to=self<|message|>ab<|eom|><|start|>assistant to=user<|message|>c",
                2,
            ),
            (
                " to=user<|message|>c<|eom|><|start|>assistant to=self<|message|>a<|eom|>\
                 <|start|>assistant to=self<|message|>b",
                2,
            ),
            (" to=user<|message|>ab", 0),
            // A recipient that only begins as itself is a tool.
            (" to=selfish<|message|>ab<|eom|>", 0),
            (
                " to=self<|message|>a<|eom|><|start|>assistant to=f<|message|>c",
                1,
            ),
            (" to=self<|message|>a<|eot|>", 2),
            (" to=self", 0),
            ("", 0),
        ] {
            for opening in [Opening::Header, Opening::HeaderUnseen] {
                let tool = Tool {
                    name: "f".to_owned(),
                    parameters: json!({}),
                };
                let format = Format::Chat {
                    opening,
                    tools: vec![tool],
                };
                let mut reader = Reader::new(&chat, format, Mode::Complete, Vec::new());
                let read = reader.read(&chat.tokenize(text));
                assert_eq!(reader.reasoning_tokens(), expected, "{text}");
                let shown = |delta: &Delta| matches!(delta, Delta::Reasoning(_));
                let shows = read.deltas.iter().any(shown);
                assert_eq!(shows, expected > 0 && opening == Opening::Header, "{text}");
            }
        }
    }

    #[test]
    fn nemochonks_reasoning_is_between_its_tags() {
        let chat = Chat::new(
            ChatFormat::NemoChonk,
            tiny::nemochonk_tokenizer(),
            tiny::nemochonk_template(),
        );
        for (text, thinking, expected) in [
            ("ab[/THINK]c", true, 2),
            ("ab", true, 2),
            ("ab[/THINK]c[THINK]d", true, 3),
            ("ab", false, 0),
            ("", true, 0),
        ] {
            let format = Format::Chat {
                opening: Opening::Bracketed { thinking },
                tools: Vec::new(),
            };
            let mut reader = Reader::new(&chat, format, Mode::Complete, Vec::new());
            reader.read(&chat.tokenize(text));
            assert_eq!(reader.reasoning_tokens(), expected, "{text}");
        }
    }

    #[test]
    fn tokens_after_a_stop_are_not_part_of_the_answer() {
        let chat = Chat::new(ChatFormat::Qwen4, tiny::tokenizer(), tiny::template());
        let stops = vec!["cd".to_owned()];
        let mut reader = Reader::new(&chat, Format::Text, Mode::Streamed, stops);
        let read = reader.read(&chat.tokenize("ab<|im_end|>cdef"));
        let texts = ["a", "b"].map(|text| Delta::Content(text.to_owned()));
        assert_eq!(read.deltas, texts);
        assert_eq!(read.tokens, 5);
        assert!(reader.stopped());
        assert_eq!(reader.read(&[97]).tokens, 0);
    }
}
