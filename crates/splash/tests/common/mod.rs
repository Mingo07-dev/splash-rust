//! Runs of the binary that must fail, and files of models that hold nothing.

use std::fs;
use std::process::Command;

/// What a run left, which must have failed.
pub struct Failure {
    pub stdout: String,
    pub stderr: String,
}

/// Runs `command`, which must end with an error.
pub fn fail(command: &mut Command) -> Failure {
    let run = command.output().expect("the binary runs");
    let text = |bytes| String::from_utf8(bytes).expect("text");
    let (stdout, stderr) = (text(run.stdout), text(run.stderr));
    assert_eq!(run.status.code(), Some(1), "{stdout}{stderr}");
    assert!(stderr.starts_with("error: "), "{stderr}");
    Failure { stdout, stderr }
}

/// The bytes of a GGUF file, a value after another.
struct Gguf(Vec<u8>);

impl Gguf {
    const U32: u32 = 4;
    const I32: u32 = 5;
    const STRING: u32 = 8;
    const ARRAY: u32 = 9;

    fn u32(&mut self, value: u32) -> &mut Self {
        self.0.extend(value.to_le_bytes());
        self
    }

    fn length(&mut self, value: usize) -> &mut Self {
        self.0.extend((value as u64).to_le_bytes());
        self
    }

    fn string(&mut self, value: &str) -> &mut Self {
        self.length(value.len()).0.extend(value.as_bytes());
        self
    }

    /// Opens an array of `length` values.
    fn array(&mut self, key: &str, kind: u32, length: usize) -> &mut Self {
        self.string(key).u32(Self::ARRAY).u32(kind).length(length)
    }
}

/// A file of the family `architecture`, called `name`, with a tokenizer and a
/// chat template, but no tensors. Returns its path.
pub fn model_without_tensors(architecture: &str, name: &str) -> String {
    // GPT-2's printable stand-in for each byte, and a control token.
    let kept = |byte: &u32| matches!(byte, 33..=126 | 161..=172 | 174..=255);
    let mut tokens: Vec<String> = (33..=255u32)
        .filter(kept)
        .chain(256..=323)
        .map(|code| char::from_u32(code).expect("a character").into())
        .collect();
    let end = tokens.len();
    tokens.push("<|endoftext|>".to_owned());

    let mut file = Gguf(b"GGUF".to_vec());
    file.u32(3).length(0).length(8);
    for (key, value) in [
        ("general.architecture", architecture),
        ("tokenizer.ggml.model", "gpt2"),
        ("tokenizer.ggml.pre", "qwen4"),
        ("tokenizer.chat_template", "{{ messages }}"),
    ] {
        file.string(key).u32(Gguf::STRING).string(value);
    }
    file.array("tokenizer.ggml.tokens", Gguf::STRING, tokens.len());
    for token in &tokens {
        file.string(token);
    }
    file.array("tokenizer.ggml.token_type", Gguf::I32, tokens.len());
    for token in 0..tokens.len() {
        let (normal, control) = (1, 3);
        file.u32(if token == end { control } else { normal });
    }
    file.array("tokenizer.ggml.merges", Gguf::STRING, 0);
    file.string("tokenizer.ggml.eos_token_id").u32(Gguf::U32);
    file.u32(end as u32);
    let path = format!("{}/{name}.gguf", env!("CARGO_TARGET_TMPDIR"));
    fs::write(&path, file.0).expect("written");
    path
}
