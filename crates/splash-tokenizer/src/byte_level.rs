//! GPT-2's byte-to-unicode mapping used by the byte-level BPE pipeline.

/// Number of byte values covered by the tables.
pub(crate) const ALPHABET: usize = 256;

/// Length of the reverse table: every mapped byte-level char code is
/// <= 0x0143, so a flat array of this size covers all of them.
const REVERSE_LEN: usize = 0x0144;

/// Byte level tables: `forward` maps a byte to its byte-level char,
/// `reverse` maps a byte-level char back to its byte.
#[derive(Debug)]
pub(crate) struct ByteLevel {
    forward: [char; ALPHABET],
    reverse: [Option<u8>; REVERSE_LEN],
}

/// Whether `byte` maps to the char with the same code point.
fn is_identity(byte: u32) -> bool {
    (33..=126).contains(&byte) || (161..=172).contains(&byte) || (174..=255).contains(&byte)
}

impl ByteLevel {
    /// Builds both tables: identity bytes map to themselves, the 68
    /// remaining bytes map to the chars 256, 257, 258, ... in order.
    pub(crate) fn build() -> Self {
        let mut forward = ['\0'; ALPHABET];
        let mut reverse = [None; REVERSE_LEN];
        let mut next: u32 = 0x0100;
        for (byte, slot) in forward.iter_mut().enumerate() {
            let candidate = if is_identity(byte as u32) {
                char::from_u32(byte as u32)
            } else {
                let c = char::from_u32(next);
                next += 1;
                c
            };
            if let Some(c) = candidate {
                *slot = c;
                reverse[c as usize] = Some(byte as u8);
            }
        }
        Self { forward, reverse }
    }

    /// Returns the byte-level char standing for `byte`.
    pub(crate) fn char_of(&self, byte: usize) -> char {
        self.forward[byte]
    }

    /// Maps the UTF-8 bytes of `text` to byte-level chars.
    pub(crate) fn encode(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len() * 2);
        for byte in text.bytes() {
            out.push(self.forward[usize::from(byte)]);
        }
        out
    }

    /// The bytes `token` stands for: its own when some char of it is not a
    /// byte char.
    pub(crate) fn decode(&self, token: &str) -> Vec<u8> {
        let byte_of = |c| self.reverse.get(c as usize).copied().flatten();
        let bytes: Option<Vec<u8>> = token.chars().map(byte_of).collect();
        bytes.unwrap_or_else(|| token.as_bytes().to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_token_that_spells_no_bytes_is_its_own_text() {
        let bytes = ByteLevel::build();
        assert_eq!(bytes.decode("Ġperò"), b" per\xf2");
        assert_eq!(bytes.decode("però ｜"), "però ｜".as_bytes());
    }

    #[test]
    fn tables_match_gpt2() {
        let bytes = ByteLevel::build();
        assert_eq!(bytes.char_of(32), 'Ġ');
        assert_eq!(bytes.char_of(10), 'Ċ');
        assert_eq!(bytes.char_of(173), '\u{0143}');
        assert_eq!(bytes.char_of(65), 'A');
        for byte in 0u16..u16::try_from(ALPHABET).expect("ALPHABET fits in u16") {
            let c = bytes.char_of(usize::from(byte));
            assert_eq!(
                bytes.reverse.get(c as usize).copied().flatten(),
                Some(u8::try_from(byte).expect("byte fits"))
            );
        }
    }
}
