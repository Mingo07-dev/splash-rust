//! Token bytes to text.

use super::tags::SENTINEL;

/// A token that means something to the parsers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tag {
    ToolCall,
    ToolCallClose,
    Think,
    ThinkEnd,
    Start,
    Message,
    /// The end of a message that another follows.
    Eom,
    /// NemoChonk's, around its reasoning.
    BracketThink,
    BracketThinkEnd,
    /// What opens a call of NemoChonk's, and what ends the function's name.
    Calls,
    Args,
}

impl Tag {
    pub const ALL: [Tag; 11] = [
        Tag::ToolCall,
        Tag::ToolCallClose,
        Tag::Think,
        Tag::ThinkEnd,
        Tag::Start,
        Tag::Message,
        Tag::Eom,
        Tag::BracketThink,
        Tag::BracketThinkEnd,
        Tag::Calls,
        Tag::Args,
    ];
    pub const QWEN4: [Tag; 4] = [Tag::ToolCall, Tag::ToolCallClose, Tag::Think, Tag::ThinkEnd];
    pub const GLIMMER: [Tag; 3] = [Tag::Start, Tag::Message, Tag::Eom];
    pub const NEMOCHONK: [Tag; 4] = [
        Tag::BracketThink,
        Tag::BracketThinkEnd,
        Tag::Calls,
        Tag::Args,
    ];

    /// The text of its token, by which a tokenizer names it.
    pub fn text(self) -> &'static str {
        match self {
            Tag::ToolCall => "<tool_call>",
            Tag::ToolCallClose => "</tool_call>",
            Tag::Think => "<think>",
            Tag::ThinkEnd => "</think>",
            Tag::Start => "<|start|>",
            Tag::Message => "<|message|>",
            Tag::Eom => "<|eom|>",
            Tag::BracketThink => "[THINK]",
            Tag::BracketThinkEnd => "[/THINK]",
            Tag::Calls => "[TOOL_CALLS]",
            Tag::Args => "[ARGS]",
        }
    }

    /// Whether it is no part of a text completion.
    pub fn is_control(self) -> bool {
        !Tag::QWEN4.contains(&self)
    }

    pub fn from_text(text: &str) -> Option<Tag> {
        Tag::ALL.into_iter().find(|tag| tag.text() == text)
    }
}

/// What one token adds to the output.
#[derive(Debug, Clone, Copy)]
pub enum Piece<'a> {
    /// The bytes of a token that is text.
    Bytes(&'a [u8]),
    Tag(Tag),
}

/// Holds the bytes of a character until it is whole. Invalid bytes are
/// replaced as `String::from_utf8_lossy` does; a character the output ends
/// in the middle of is dropped with the decoder.
#[derive(Debug, Default)]
pub struct Decoder {
    pending: Vec<u8>,
}

impl Decoder {
    pub fn push(&mut self, piece: Piece<'_>, text: &mut String) {
        match piece {
            Piece::Bytes(bytes) => {
                self.pending.extend_from_slice(bytes);
                self.drain(text);
            }
            Piece::Tag(tag) => {
                self.end_run(text);
                text.push(SENTINEL);
                text.push_str(tag.text());
            }
        }
    }

    /// Gives the bytes a tag ends the run of, whole or not.
    pub fn end_run(&mut self, text: &mut String) {
        append(text, &String::from_utf8_lossy(&self.pending));
        self.pending.clear();
    }

    fn drain(&mut self, text: &mut String) {
        let mut read = 0;
        for chunk in self.pending.utf8_chunks() {
            append(text, chunk.valid());
            read += chunk.valid().len();
            let invalid = chunk.invalid();
            let ends_here = read + invalid.len() == self.pending.len();
            let unfinished = ends_here
                && std::str::from_utf8(invalid).is_err_and(|error| error.error_len().is_none());
            if invalid.is_empty() || unfinished {
                break;
            }
            text.push(char::REPLACEMENT_CHARACTER);
            read += invalid.len();
        }
        self.pending.drain(..read);
    }
}

fn append(text: &mut String, decoded: &str) {
    text.extend(decoded.chars().filter(|&character| character != SENTINEL));
}
