//! End-to-end checks against a real Qwen4 GGUF file.
//!
//! Run with:
//! SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-tokenizer --test m6_tokenizer -- --ignored

use std::path::PathBuf;
use std::time::Instant;

use splash_tokenizer::Tokenizer;

/// Opens the GGUF file named by `SPLASH_RUST_M6_GGUF` and builds its tokenizer.
fn tokenizer() -> Tokenizer {
    let path = std::env::var_os("SPLASH_RUST_M6_GGUF")
        .unwrap_or_else(|| panic!("SPLASH_RUST_M6_GGUF must point to a Qwen4 GGUF file"));
    let path = PathBuf::from(path);
    let file = splash_gguf::GgufFile::open(&path).expect("the GGUF file must open");
    Tokenizer::from_metadata(&file.header().metadata).expect("the metadata must build a tokenizer")
}

/// The vocabulary and special ids of the Qwen4 model.
#[test]
#[ignore = "needs a Qwen4 GGUF file: set SPLASH_RUST_M6_GGUF"]
fn vocabulary_and_special_tokens() {
    let tok = tokenizer();
    assert_eq!(tok.vocab_size(), 248_320);
    assert_eq!(tok.eos_id(), 248_046);
    assert_eq!(tok.pad_id(), Some(248_044));
    assert_eq!(tok.bos_id(), None);
}

/// Text survives an encode/decode round trip.
#[test]
#[ignore = "needs a Qwen4 GGUF file: set SPLASH_RUST_M6_GGUF"]
fn text_round_trips() {
    let tok = tokenizer();
    for text in [
        "The quick brown fox jumps over the lazy dog.",
        "Perché la città è già stata risoluta: sì, è così.",
        "東京はにぎやかな街です。自然言語処理は面白い。",
        "Mixed 🙂 emoji and ünïcödé — plus 中文!",
        "fn main() {\n    println!(\"  indented  \");\n}",
        "<|im_start|>user\nciao<|im_end|>\n",
    ] {
        let ids = tok.encode(text, true);
        assert_eq!(
            tok.decode(&ids, false),
            text,
            "round trip failed for {text:?}"
        );
    }
}

/// Encoding 1 MB of repeated mixed text stays under 2 s in release.
#[test]
#[ignore = "needs a Qwen4 GGUF file: set SPLASH_RUST_M6_GGUF"]
fn encodes_one_megabyte_under_two_seconds() {
    let tok = tokenizer();
    let unit = "Hello, world!  It's 2026. 東京 🙂 <think> hmm\n";
    let text: String = unit.repeat((1024 * 1024) / unit.len() + 1);
    assert!(text.len() >= 1024 * 1024);
    let start = Instant::now();
    let ids = tok.encode(&text, true);
    let elapsed = start.elapsed().as_secs_f64();
    eprintln!(
        "encoded {} tokens in {:.3} s ({:.0} tokens/s)",
        ids.len(),
        elapsed,
        ids.len() as f64 / elapsed
    );
    if !cfg!(debug_assertions) {
        assert!(elapsed < 2.0, "encoding 1 MB took {elapsed:.3} s");
    }
}
