# splash-rust

**Unofficial** Rust port of [Splash](https://github.com/incoai/splash), a local
LLM engine. Not affiliated with Splash or incoai.

## Status

P0 (bootstrap): the workspace skeleton exists, nothing runs yet.

## Target hardware

Apple M1 Max with 64 GB is the tested target. Other Apple Silicon Macs are
expected to work but are untested.

## Build and test

```sh
cargo build --release
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

Reference sources (pinned upstream versions, read only) are fetched into the
gitignored `reference/` directory with:

```sh
scripts/fetch-reference.sh
```

## Licence

Apache-2.0, see `LICENSE`, `NOTICE` and `THIRD_PARTY_NOTICES.md`.
