//! The vision oracle of Muse Glimmer: what splash-m1 was asked, and its files
//! (`scripts/oracle/dump_vision.py`).

use std::path::Path;

use serde_json::{Value, json};

/// The JSON of one of its files.
pub fn json(file: &str) -> Value {
    serde_json::from_slice(&bytes(file)).expect(file)
}

pub fn list(value: &Value) -> &[Value] {
    value.as_array().expect("a list")
}

pub fn text(value: &Value) -> &str {
    value.as_str().expect("a text")
}

/// The request of a case of `prompts.json`, as splash-m1 got it.
pub fn request(case: &Value) -> Value {
    let mut messages = case["messages"].clone();
    for message in messages.as_array_mut().expect("messages") {
        for part in message["content"].as_array_mut().into_iter().flatten() {
            if let Some(name) = part["picture"].as_str() {
                *part = picture_part(&json!(picture_url(name)));
            }
        }
    }
    let mut body = json!({
        "messages": messages,
        "max_tokens": 128,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": false, "current_date": "2026-12-27"},
    });
    if let Some(tools) = case.get("tools") {
        body["tools"] = tools.clone();
    }
    body
}

pub fn picture_part(url: &Value) -> Value {
    json!({"type": "image_url", "image_url": {"url": url}})
}

/// The picture `name` of the cases, as a `data:` URL.
pub fn picture_url(name: &str) -> String {
    let cases = json("cases.json");
    let mut pictures = list(&cases["pictures"]).iter();
    let named = pictures.find(|picture| picture["name"] == name);
    data_url(text(&named.expect(name)["file"]))
}

/// A file of the oracle as a `data:` URL.
pub fn data_url(file: &str) -> String {
    let kind = match file.rsplit_once('.').expect("a suffix").1 {
        "jpg" => "jpeg",
        kind => kind,
    };
    format!("data:image/{kind};base64,{}", base64(&bytes(file)))
}

fn bytes(file: &str) -> Vec<u8> {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = folder
        .join("../../testdata/oracle/glimmer/vision")
        .join(file);
    std::fs::read(&path)
        .unwrap_or_else(|err| panic!("{file}: {err}; run scripts/oracle/dump_vision.py"))
}

fn base64(bytes: &[u8]) -> String {
    const DIGITS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut text = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for three in bytes.chunks(3) {
        let byte = |at: usize| u32::from(three.get(at).copied().unwrap_or(0));
        let bits = byte(0) << 16 | byte(1) << 8 | byte(2);
        for digit in 0..4 {
            let value = bits >> (18 - 6 * digit) & 63;
            let missing = digit > three.len();
            text.push(if missing {
                '='
            } else {
                DIGITS[value as usize].into()
            });
        }
    }
    text
}
