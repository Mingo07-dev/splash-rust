//! Compares M6's tokenizer and chat template with splash-m1's own output.
//!
//! Run with:
//! SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-tokenizer --test m6_oracle -- --ignored

mod common;

use common::Oracle;

fn oracle() -> Oracle {
    Oracle::open("SPLASH_RUST_M6_GGUF", "tokenizer")
}

#[test]
#[ignore = "needs a Qwen4 GGUF file and the oracle dump"]
fn texts_match_splash_m1() {
    oracle().check_texts();
}

#[test]
#[ignore = "needs a Qwen4 GGUF file and the oracle dump"]
fn chats_match_splash_m1() {
    let oracle = oracle();
    for case in oracle.chats() {
        let mut options = common::options(case);
        let thinking = case["enable_thinking"].clone();
        options
            .kwargs
            .insert("enable_thinking".to_owned(), thinking);
        oracle.check_chat(case, &options, "");
    }
}
