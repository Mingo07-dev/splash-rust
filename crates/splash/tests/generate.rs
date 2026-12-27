//! `splash generate` with what it cannot run.

// The binary needs an Apple-silicon Mac; elsewhere it is not tested.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::process::Command;

use common::{fail, model_without_tensors};

#[test]
fn a_model_that_does_not_load_writes_nothing() {
    let model = model_without_tensors("muse-glimmer", "glimmer-draft");
    let mut command = Command::new(env!("CARGO_BIN_EXE_splash"));
    command.args(["generate", "--model", &model, "--draft", "d"]);
    let failure = fail(command.args(["--prompt", "Hi"]));
    assert_eq!(failure.stdout, "");
    let error = "error: metadata muse-glimmer.block_count: expected 52, found None\n";
    assert_eq!(failure.stderr, error);
}
