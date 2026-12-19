//! Header of the real M6 GGUF. Needs the model: run with
//! `SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-gguf -- --ignored`.

use std::io::Read;

use splash_gguf::{Value, parse_header};

/// The M6 header (vocabulary and merges included) fits well within this prefix.
const HEADER_PREFIX_BYTES: u64 = 64 << 20;

#[test]
#[ignore = "needs the M6 GGUF (SPLASH_RUST_M6_GGUF)"]
fn parses_the_m6_header() {
    let path = std::env::var("SPLASH_RUST_M6_GGUF").expect("SPLASH_RUST_M6_GGUF is set");
    let mut prefix = Vec::new();
    std::fs::File::open(path)
        .expect("the M6 GGUF opens")
        .take(HEADER_PREFIX_BYTES)
        .read_to_end(&mut prefix)
        .expect("the M6 GGUF reads");

    let header = parse_header(&prefix).expect("the M6 header parses");

    assert_eq!(header.version, 3);
    assert_eq!(header.tensor_count, 912);
    assert_eq!(header.metadata.len(), 67);
    assert_eq!(header.alignment, 32);
    let metadata = &header.metadata;
    assert_eq!(
        metadata.get_str("general.architecture").unwrap(),
        Some("qwen4exp")
    );
    assert_eq!(metadata.get_u64("qwen4exp.block_count").unwrap(), Some(41));
    assert_eq!(
        metadata.get_u64("qwen4exp.expert_count").unwrap(),
        Some(256)
    );
    let tokens = metadata
        .get("tokenizer.ggml.tokens")
        .and_then(Value::as_array);
    assert_eq!(tokens.map(<[Value]>::len), Some(248_320));
    let merges = metadata
        .get("tokenizer.ggml.merges")
        .and_then(Value::as_array);
    assert_eq!(merges.map(<[Value]>::len), Some(247_587));
}
