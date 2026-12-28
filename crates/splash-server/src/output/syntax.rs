//! How a model family writes a call of a tool.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee) and 1.9.1-m1.1
//! (353ce8f3), server/chat_format.py, ToolCallSyntax (Apache-2.0; see NOTICE).
//! Changes: the tagged formats only, their ends written out.

use super::tags::{CALL_OPEN, MESSAGE, THINK_END, TOOL_CALL_CLOSE};

#[derive(Debug)]
pub struct Syntax {
    /// What stands before the name of the function.
    pub call_open: &'static str,
    /// What ends the function's name.
    pub name_end: &'static str,
    /// What follows the name of a function that was not offered, if it is a
    /// call; a name alone tells one if empty.
    pub block_open: &'static str,
    /// A call is a message of its own: white space after it is no text.
    pub is_message: bool,
    /// What the text around the calls may hold that is not text, with tools
    /// offered and without.
    pub text_markers: [&'static [&'static str]; 2],
    pub parameter_open: &'static str,
    /// What ends the name of a parameter.
    pub parameter_named: &'static str,
    /// The names of parameters are escaped as in XML.
    pub escapes_names: bool,
    /// What may stand before a value and is no part of it.
    pub value_lead: &'static str,
    /// What may follow the function's name or a parameter: another parameter,
    /// the end of the arguments, or [`Syntax::call_close`].
    pub call_tags: &'static [&'static str],
    /// What may stand after the arguments' end.
    pub call_close: &'static str,
    /// What ends a value: one of [`Syntax::value_closes`] with one of
    /// [`Syntax::call_tags`] after it, so a value may hold the tags themselves.
    pub value_ends: &'static [&'static str],
    pub value_closes: &'static [&'static str],
}

impl Syntax {
    /// The length of the value's close that `end`, one of
    /// [`Syntax::value_ends`], begins with.
    pub fn close_of(&self, end: &str) -> usize {
        let closes = self.value_closes.iter();
        let lengths = closes.filter(|&&close| end.starts_with(close));
        lengths.map(|close| close.len()).max().unwrap_or(0)
    }
}

pub const QWEN4: Syntax = Syntax {
    call_open: CALL_OPEN,
    name_end: ">",
    block_open: "",
    is_message: false,
    text_markers: [&[CALL_OPEN, THINK_END], &[THINK_END]],
    parameter_open: "<parameter=",
    parameter_named: ">",
    escapes_names: false,
    value_lead: "\n",
    call_tags: &["<parameter=", "</function>", TOOL_CALL_CLOSE],
    call_close: TOOL_CALL_CLOSE,
    value_ends: &[
        "\n</parameter>\n<parameter=",
        "\n</parameter>\n</function>",
        "\n</parameter>\n\u{FDD0}</tool_call>",
    ],
    value_closes: &["\n</parameter>\n"],
};

const HEADER_OPEN: &str = "\u{FDD0}<|start|>assistant to=";

/// A message to the function, whose text holds the arguments. The line breaks
/// between its tags may be missing.
pub const GLIMMER: Syntax = Syntax {
    call_open: HEADER_OPEN,
    name_end: MESSAGE,
    block_open: "\u{FDD0}<|message|><atem:function_calls>",
    is_message: true,
    text_markers: [&[HEADER_OPEN], &[]],
    parameter_open: "<atem:parameter name=\"",
    parameter_named: "\">",
    escapes_names: true,
    value_lead: "",
    call_tags: &["<atem:parameter name=\"", "</atem:invoke>"],
    call_close: "</atem:function_calls>",
    value_ends: &[
        "</atem:parameter>\n<atem:parameter name=\"",
        "</atem:parameter>\n</atem:invoke>",
        "</atem:parameter><atem:parameter name=\"",
        "</atem:parameter></atem:invoke>",
    ],
    value_closes: &["</atem:parameter>\n", "</atem:parameter>"],
};
