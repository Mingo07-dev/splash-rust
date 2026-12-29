//! Compares NemoChonk Nano's tokenizer and chat template with those of
//! iansltx's engine, which are Mistral's own.
//!
//! The references come from `scripts/oracle/dump_nemo.py tokens`. Run with:
//! SPLASH_RUST_NEMO_GGUF=<path> cargo test -p splash-tokenizer --test nemo_oracle -- --ignored

mod common;

use common::Oracle;
use serde_json::json;

/// Rendered with the user's tags kept as text, which is the server's work and
/// not the template's.
const SERVER_ONLY: &str = "spelled_tags";

fn oracle() -> Oracle {
    Oracle::open("SPLASH_RUST_NEMO_GGUF", "nemo/tokenizer")
}

#[test]
#[ignore = "needs a NemoChonk GGUF file and the oracle dump"]
fn texts_match_mistrals_tokenizer() {
    oracle().check_texts();
}

/// Three megabytes of books, as the long-context tests feed them.
#[test]
#[ignore = "needs a NemoChonk GGUF file and the oracle dump"]
fn the_long_text_matches_mistrals_tokenizer() {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/oracle");
    let read = |name: &str| {
        let path = format!("{folder}/{name}");
        std::fs::read(&path).unwrap_or_else(|error| panic!("{path}: {error}"))
    };
    let text = String::from_utf8(read("long/haystack.txt")).expect("UTF-8");
    let ids = read("nemo/long/ids.u32");
    let want: Vec<u32> = ids
        .as_chunks()
        .0
        .iter()
        .map(|id| u32::from_le_bytes(*id))
        .collect();
    let got = oracle().tokenizer.encode_raw(&text);
    let differs = got.iter().zip(&want).position(|(got, want)| got != want);
    assert_eq!((got.len(), differs), (want.len(), None));
}

#[test]
#[ignore = "needs a NemoChonk GGUF file and the oracle dump"]
fn chats_match_mistrals_template() {
    let oracle = oracle();
    for case in oracle
        .chats()
        .iter()
        .filter(|case| case["name"] != SERVER_ONLY)
    {
        let mut options = common::options(case);
        let thinks = case["enable_thinking"] == json!(true);
        let asked = case.get("reasoning_effort").cloned();
        let effort = match asked {
            _ if !thinks => json!("low"),
            Some(effort) => effort,
            None => json!("high"),
        };
        options.kwargs.insert("reasoning_effort".to_owned(), effort);
        // The engine opens the reasoning, which the template leaves out.
        let added = match (options.add_generation_prompt, thinks) {
            (false, _) => "",
            (true, true) => "[THINK]",
            (true, false) => "[THINK][/THINK]",
        };
        oracle.check_chat(case, &options, added);
    }
}
