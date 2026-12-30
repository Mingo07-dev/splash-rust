# Contributing

Reports from other Macs are as welcome as code. For a larger change, open an issue first,
so that nobody works twice on the same thing.

## Without writing code

- **Try it on your Mac** and fill in the *Speed or compatibility report* form, also when
  all went well: only an M1 Max with 64 GB has been tested.
- **Try a model file** that is not in the README and tell us whether it loads.

## Build and test

```sh
cargo build --release
cargo test --workspace
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

These need no model, and the last three must pass before a pull request. The tests use the
GPU. GitHub runs them too, but its machines may have no GPU that can take our kernels, so
say in the pull request on which Mac you ran them.

Tests that need a model are ignored by default. Each names what it wants in an environment
variable, such as `SPLASH_RUST_GLIMMER_GGUF`, and many also compare with reference outputs
made by the scripts in `scripts/oracle/`. `AGENTS.md` lists every command.
If you cannot run them, say so; we will.

## Where things are

`AGENTS.md` has the map of the code (*Codebase map*). In short: `crates/splash-model` has
the model graphs and the operations they are made of, `crates/splash-engine` the decoding
loop and the draft, `crates/splash-server` the API, `kernels/` the Metal sources, whose
[README](kernels/README.md) says where each comes from.

## What we ask of a change

- **Same output.** An optimisation must leave greedy tokens as they are, or the change says
  where and why they differ.
- **Measured.** A claim about speed comes with numbers before and after, on a named Mac
  with nothing else on the GPU.
- **Tested.** A fix or a feature comes with a test that fails without it.
- **Small.** One subject per pull request, against the `dev` branch.
- **No new dependency** without a reason in the description, and no network access while
  the program runs.
- **Attributed.** A file translated or copied from another project says so at its top,
  naming the project, the file and the commit; a new source goes in
  `THIRD_PARTY_NOTICES.md`. Only licences compatible with Apache-2.0.
- No models, secrets or personal paths in the repository.

Much of this code is written with AI agents, and yours may be too; you answer for what you
send, as we do.

By contributing you agree that your work is under the Apache-2.0 licence of the project.
