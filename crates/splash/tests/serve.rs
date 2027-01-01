//! `splash serve` with nothing it could serve.

// The binary needs an Apple-silicon Mac; elsewhere it is not tested.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::process::Command;

use common::{Failure, fail, model_without_tensors};

/// Nobody may see it again.
const KEY: &str = "the-key-of-this-test";
const NO_FILE: &str = "/no/such/projector";

/// Serves the file `model` as LLMBar would, with `more` options.
fn fail_to_serve(model: &str, more: &[&str]) -> Failure {
    let mut command = Command::new(env!("CARGO_BIN_EXE_splash"));
    command
        .args(["serve", "--model", "local/m6", "--model-dir", model])
        .args(["--offline", "--max-cache-disk", "0", "--verify-rows", "all"])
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
    assert_eq!(lines, ["Loading · model m6"]);
}

#[test]
fn a_family_it_does_not_run_is_named() {
    let failure = fail_to_serve(&model_without_tensors("llama", "llama"), &[]);
    let error =
        "the architecture llama is not supported, only qwen4exp, muse-glimmer and nemochonk";
    assert!(failure.stderr.contains(error), "{}", failure.stderr);
}

#[test]
fn both_families_are_served_with_or_without_a_draft() {
    for family in ["qwen4exp", "muse-glimmer"] {
        let model = model_without_tensors(family, family);
        for more in [&[][..], &["--draft-model", "d"]] {
            // It is taken for a model, whose tensors are then missing.
            let Failure { stdout, stderr } = fail_to_serve(&model, more);
            assert!(stdout.contains("Loading · model m6"), "{stdout}");
            assert!(!stderr.contains("not supported"), "{stderr}");
        }
    }
}

/// Before anything is loaded, or a client told to wait.
#[test]
fn a_projector_that_cannot_serve_is_an_error() {
    for family in ["qwen4exp", "muse-glimmer"] {
        let model = model_without_tensors(family, &format!("blind-{family}"));
        for (projector, error) in [
            (NO_FILE, "error: --mmproj: "),
            // It opens, but the pictures of the model have no tokens.
            (
                &model,
                "error: the model's vocabulary has no tokens for pictures\n",
            ),
        ] {
            let failure = fail_to_serve(&model, &["--mmproj", projector]);
            assert_eq!(failure.stdout, "");
            assert!(failure.stderr.starts_with(error), "{}", failure.stderr);
        }
        let blind = ["--mmproj", NO_FILE, "--language-only"];
        let Failure { stdout, stderr } = fail_to_serve(&model, &blind);
        assert!(stdout.contains("Loading · model m6"), "{stdout}{stderr}");
    }
}

#[test]
fn a_context_longer_than_the_models_is_refused() {
    for (family, asked, most) in [
        ("qwen4exp", "524289", "524288"),
        ("muse-glimmer", "131073", "131072"),
        ("nemochonk", "131073", "131072"),
    ] {
        let path = model_without_tensors(family, &format!("long-context-{family}"));
        let failure = fail_to_serve(&path, &["--max-context", asked]);
        let error = format!("error: --max-context {asked} exceeds {most}\n");
        assert_eq!(failure.stderr, error);
    }
}

#[test]
fn what_it_would_not_do_is_refused() {
    let failure = fail_to_serve("m6.gguf", &["--kv-format", "int8"]);
    let error = "error: --kv-format int8 is not supported, only bf16\n\nUsage: ";
    assert!(failure.stderr.starts_with(error), "{}", failure.stderr);
}
