//! The bytes of a `data:` URL. Translated from `server/images.py` of
//! paperniuk/splash 1.9.1-m1.1 (Apache-2.0; see NOTICE), with the lenience of
//! the `base64.b64decode(..., validate=True)` of CPython 3.13 it calls.

use crate::ImageError;

/// The most bytes a picture's file may hold.
const MAX_BYTES: usize = 32 * 1024 * 1024;

/// The longest text that encodes [`MAX_BYTES`]: padded, and wrapped at 76
/// columns with a two-character break after each line.
const MAX_TEXT: usize = {
    let characters = 4 * MAX_BYTES.div_ceil(3);
    characters + 2 * characters.div_ceil(76)
};

/// The file a `data:` URL holds. No other URL is read: nothing is fetched and
/// no local file is opened.
pub fn decode_data_url(url: &str) -> Result<Vec<u8>, ImageError> {
    let rest = url.strip_prefix("data:").ok_or(ImageError::NotDataUrl)?;
    let (header, encoded) = rest.split_once(',').unwrap_or((rest, ""));
    if !header.contains(";base64") {
        return Err(ImageError::NotBase64);
    }
    // Upstream counts characters, of which a text holds at most its bytes.
    if encoded.len() > MAX_TEXT && encoded.chars().count() > MAX_TEXT {
        return Err(ImageError::TooLarge);
    }
    let bytes = decode_base64(encoded.as_bytes()).ok_or(ImageError::BadBase64)?;
    if bytes.len() > MAX_BYTES {
        return Err(ImageError::TooLarge);
    }
    Ok(bytes)
}

/// Standard or URL-safe base64, wrapped or not, padded or not. Padding may only
/// end the text; `None` for any other text.
fn decode_base64(text: &[u8]) -> Option<Vec<u8>> {
    let mut bytes = Vec::with_capacity(text.len() / 4 * 3 + 3);
    let mut bits = 0u32;
    let mut digits = 0usize;
    let mut pads = 0usize;
    for &character in text {
        let value = match character {
            b' ' | b'\t' | b'\n' | b'\r' => continue,
            b'A'..=b'Z' => character - b'A',
            b'a'..=b'z' => character - b'a' + 26,
            b'0'..=b'9' => character - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => {
                pads += 1;
                continue;
            }
            _ => return None,
        };
        if pads > 0 {
            return None;
        }
        bits = bits << 6 | u32::from(value);
        digits += 1;
        if digits.is_multiple_of(4) {
            bytes.extend_from_slice(&bits.to_be_bytes()[1..]);
            bits = 0;
        }
    }
    // Upstream pads the text to whole groups of four before it decodes, so
    // missing padding is added and the padding it has must not be too much.
    let missing = (4 - (digits + pads) % 4) % 4;
    let pads = pads + missing;
    match digits % 4 {
        0 if pads == 0 => {}
        2 if pads == 2 => bytes.push((bits >> 4) as u8),
        3 if pads == 1 => bytes.extend_from_slice(&((bits >> 2) as u16).to_be_bytes()),
        _ => return None,
    }
    Some(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decoded(text: &str) -> Result<Vec<u8>, ImageError> {
        decode_data_url(&format!("data:image/png;base64,{text}"))
    }

    #[test]
    fn standard_url_safe_wrapped_and_unpadded_texts_decode() {
        for text in ["+/8=", "-_8=", "+/8", " +/\r\n8 =\t"] {
            assert_eq!(decoded(text), Ok(vec![0xfb, 0xff]), "{text:?}");
        }
        assert_eq!(decoded("QUJD"), Ok(b"ABC".to_vec()));
        assert_eq!(decoded("QQ=="), Ok(b"A".to_vec()));
        assert_eq!(decoded(""), Ok(Vec::new()));
    }

    #[test]
    fn other_texts_are_refused() {
        for text in [
            "@@@@", "QUJDR", "QQ===", "QUJD=", "QQ==QQ", "QQ=Q", "=", "QUJé",
        ] {
            assert_eq!(decoded(text), Err(ImageError::BadBase64), "{text:?}");
        }
    }

    #[test]
    fn only_base64_data_urls_are_read() {
        for url in [
            "https://example.invalid/a.png",
            "file:///etc/hosts",
            "DATA:,",
            "",
        ] {
            assert_eq!(decode_data_url(url), Err(ImageError::NotDataUrl), "{url}");
        }
        assert_eq!(
            decode_data_url("data:image/png,abcd"),
            Err(ImageError::NotBase64)
        );
        assert_eq!(decode_data_url("data:image/png;base64"), Ok(Vec::new()));
    }

    #[test]
    fn size_is_bounded_before_and_after_decoding() {
        let text = "A".repeat(MAX_TEXT + 1);
        assert_eq!(decoded(&text), Err(ImageError::TooLarge));
        let text = "A".repeat((MAX_BYTES + 1) / 3 * 4 + 4);
        assert_eq!(decoded(&text), Err(ImageError::TooLarge));
    }
}
