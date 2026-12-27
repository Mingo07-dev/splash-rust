//! `splash serve` with nothing it could serve.

// The binary needs an Apple-silicon Mac; elsewhere it is not tested.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::fs;
use std::process::Command;

/// Nobody may see it again.
const KEY: &str = "the-key-of-this-test";

/// What a run left, which must have failed.
struct Failure {
    stdout: String,
    stderr: String,
}

/// Serves the file `model` as LLMBar would, with `more` options.
fn fail_to_serve(model: &str, more: &[&str]) -> Failure {
    let run = Command::new(env!("CARGO_BIN_EXE_splash"))
        .args(["serve", "--model", "local/m6", "--model-dir", model])
        .args(["--mmproj", "/no/such/projector", "--offline"])
        .args(["--max-cache-disk", "0", "--verify-rows", "all"])
        .args(["--kv-format", "bf16", "--host", "127.0.0.1", "--port", "0"])
        .args(["--api-key", KEY, "--served-model-name", "m6"])
        .args(more)
        .output()
        .expect("the binary runs");
    let text = |bytes| String::from_utf8(bytes).expect("text");
    let failure = Failure {
        stdout: text(run.stdout),
        stderr: text(run.stderr),
    };
    let Failure { stdout, stderr } = &failure;
    assert_eq!(run.status.code(), Some(1), "{stdout}{stderr}");
    assert!(stderr.starts_with("error: "), "{stderr}");
    assert!(!stdout.contains(KEY) && !stderr.contains(KEY));
    failure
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
fn model_without_tensors(architecture: &str, name: &str) -> String {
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

#[test]
fn a_file_that_is_no_model_is_an_error() {
    let failure = fail_to_serve(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"), &[]);
    assert_eq!(failure.stdout, "");
}

#[test]
fn a_model_that_does_not_load_ends_the_process() {
    let path = model_without_tensors("qwen4exp", "no-tensors");
    let Failure { stdout, .. } = fail_to_serve(&path, &[]);
    let lines: Vec<&str> = stdout
        .lines()
        .map(|line| line.split_once(' ').expect("a time").1)
        .collect();
    let ignored = "--mmproj is ignored: this server takes no images";
    assert_eq!(lines, ["Loading · model m6", ignored]);
}

#[test]
fn a_family_it_does_not_run_is_named() {
    let failure = fail_to_serve(&model_without_tensors("llama", "llama"), &[]);
    let error = "the architecture llama is not supported, only qwen4exp";
    assert!(failure.stderr.contains(error), "{}", failure.stderr);
}

#[test]
fn a_context_longer_than_the_models_is_refused() {
    let path = model_without_tensors("qwen4exp", "long-context");
    let failure = fail_to_serve(&path, &["--max-context", "524289"]);
    assert_eq!(
        failure.stderr,
        "error: --max-context 524289 exceeds 524288\n"
    );
}

#[test]
fn what_it_would_not_do_is_refused() {
    let failure = fail_to_serve("m6.gguf", &["--kv-format", "int8"]);
    let error = "error: --kv-format int8 is not supported, only bf16\n\nUsage: ";
    assert!(failure.stderr.starts_with(error), "{}", failure.stderr);
}
