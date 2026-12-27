//! `splash serve` with nothing it could serve.

// The binary needs an Apple-silicon Mac; elsewhere it is not tested.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::process::Command;

use common::{Failure, fail, model_without_tensors};

/// Nobody may see it again.
const KEY: &str = "the-key-of-this-test";

/// Serves the file `model` as LLMBar would, with `more` options.
fn fail_to_serve(model: &str, more: &[&str]) -> Failure {
    let mut command = Command::new(env!("CARGO_BIN_EXE_splash"));
    command
        .args(["serve", "--model", "local/m6", "--model-dir", model])
        .args(["--mmproj", "/no/such/projector", "--offline"])
        .args(["--max-cache-disk", "0", "--verify-rows", "all"])
        .args(["--kv-format", "bf16", "--host", "127.0.0.1", "--port", "0"])
        .args(["--api-key", KEY, "--served-model-name", "m6"])
        .args(more);
    let failure = fail(&mut command);
    let Failure { stdout, stderr } = &failure;
    assert!(!stdout.contains(KEY) && !stderr.contains(KEY));
    failure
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
    let error = "the architecture llama is not supported, only qwen4exp and muse-glimmer";
    assert!(failure.stderr.contains(error), "{}", failure.stderr);
}

#[test]
fn a_family_only_generate_runs_is_refused_at_once() {
    let model = model_without_tensors("muse-glimmer", "glimmer");
    for more in [&[][..], &["--draft-model", "d"]] {
        let failure = fail_to_serve(&model, more);
        assert_eq!(failure.stdout, "");
        let error = "error: serve does not run Muse Glimmer yet, only generate does\n";
        assert_eq!(failure.stderr, error);
    }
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
