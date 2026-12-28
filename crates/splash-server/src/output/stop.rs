//! Stop sequences, found in the text as the client would read it: the marks
//! of tags do not count, and no tag is ever cut in two.

use super::decode::Tag;
use super::tags::SENTINEL;

#[derive(Debug)]
struct Stop {
    characters: Vec<char>,
    /// For each prefix, the length of its longest end that is also a prefix.
    fallback: Vec<usize>,
    /// How much of the stop the text ends with.
    matched: usize,
}

impl Stop {
    fn new(text: &str) -> Stop {
        let characters: Vec<char> = text.chars().collect();
        let mut fallback = vec![0; characters.len()];
        let mut length = 0;
        for index in 1..characters.len() {
            while length > 0 && characters[index] != characters[length] {
                length = fallback[length - 1];
            }
            length += usize::from(characters[index] == characters[length]);
            fallback[index] = length;
        }
        Stop {
            characters,
            fallback,
            matched: 0,
        }
    }

    /// Whether `character` completes the stop.
    fn advance(&mut self, character: char) -> bool {
        while self.matched > 0 && self.characters[self.matched] != character {
            self.matched = self.fallback[self.matched - 1];
        }
        self.matched += usize::from(self.characters[self.matched] == character);
        self.matched == self.characters.len()
    }
}

#[derive(Debug)]
pub struct Stops {
    stops: Vec<Stop>,
    /// Text that a stop may still cut.
    held: String,
    matched: bool,
}

impl Stops {
    pub fn new(stops: Vec<String>) -> Stops {
        let stops = stops.iter().filter(|stop| !stop.is_empty());
        Stops {
            stops: stops.map(|stop| Stop::new(stop)).collect(),
            held: String::new(),
            matched: false,
        }
    }

    pub fn matched(&self) -> bool {
        self.matched
    }

    /// Takes more text and returns what no stop can cut any more: at a
    /// match, what comes before it.
    pub fn push(&mut self, text: &str) -> String {
        if self.matched {
            return String::new();
        }
        for character in text.chars() {
            self.held.push(character);
            if character == SENTINEL {
                continue;
            }
            let mut complete = 0;
            for stop in &mut self.stops {
                if stop.advance(character) {
                    complete = complete.max(stop.matched);
                }
            }
            if complete > 0 {
                self.matched = true;
                let cut = self.boundary(complete);
                self.held.truncate(cut);
                return std::mem::take(&mut self.held);
            }
        }
        let begun = self.stops.iter().map(|stop| stop.matched).max();
        let cut = self.boundary(begun.unwrap_or(0));
        self.held.drain(..cut).collect()
    }

    /// The text held when the output, or a part of it that no stop goes on
    /// past, ends with no match.
    pub fn finish(&mut self) -> String {
        for stop in &mut self.stops {
            stop.matched = 0;
        }
        std::mem::take(&mut self.held)
    }

    /// Where the last `count` characters read start, moved back to the mark
    /// of a tag it falls inside.
    fn boundary(&self, count: usize) -> usize {
        let mut read = self.held.char_indices().rev();
        let mut visible = read.by_ref().filter(|&(_, c)| c != SENTINEL);
        let cut = match count {
            0 => self.held.len(),
            _ => visible.nth(count - 1).map_or(0, |(at, _)| at),
        };
        let Some(mark) = self.held[..cut].rfind(SENTINEL) else {
            return cut;
        };
        let after = &self.held[mark + SENTINEL.len_utf8()..];
        let whole = Tag::ALL.iter().find(|tag| after.starts_with(tag.text()));
        let inside = match whole {
            Some(tag) => cut < mark + SENTINEL.len_utf8() + tag.text().len(),
            None => Tag::ALL.iter().any(|tag| tag.text().starts_with(after)),
        };
        if inside { mark } else { cut }
    }
}
