//! Tags written as tokens. In the parsers' text each follows [`SENTINEL`],
//! which the text of a model never holds: text that spells a tag has none.

/// A noncharacter, removed from decoded text.
pub const SENTINEL: char = '\u{FDD0}';

pub const THINK_END: &str = "\u{FDD0}</think>";
pub const TOOL_CALL_CLOSE: &str = "\u{FDD0}</tool_call>";
/// What the chat template writes to open a call.
pub const CALL_OPEN: &str = "\u{FDD0}<tool_call>\n<function=";
/// What stand before a message's header and before its text.
pub const START: &str = "\u{FDD0}<|start|>";
pub const MESSAGE: &str = "\u{FDD0}<|message|>";

/// `text` as the client reads it.
pub fn unmark(text: &str) -> String {
    text.replace(SENTINEL, "")
}

/// Where the first of `markers` in `text` starts, and which it is.
pub fn find_first(text: &str, markers: &[&str]) -> Option<(usize, usize)> {
    markers
        .iter()
        .enumerate()
        .filter_map(|(which, marker)| text.find(marker).map(|at| (at, which)))
        .min()
}

/// Where the longest end of `text` that may begin one of `markers` starts;
/// the length of `text` if none does.
pub fn partial_start(text: &str, markers: &[&str]) -> usize {
    let longest = markers.iter().map(|marker| marker.len()).max().unwrap_or(0);
    let begins = |end: &str| {
        markers
            .iter()
            .any(|marker| end.len() < marker.len() && marker.starts_with(end))
    };
    (text.len().saturating_sub(longest)..text.len())
        .find(|&at| text.is_char_boundary(at) && begins(&text[at..]))
        .unwrap_or(text.len())
}
