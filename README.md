# splash-rust

**Unofficial** Rust port of [Splash](https://github.com/incoai/splash), a local
LLM engine. Not affiliated with Splash or incoai.

## Status

Early: `splash generate` runs two models on the GPU, greedy or sampled: M6 Cyber
(a Qwen4-35B-A3B GGUF), up to 524,288 tokens with the prompt, and Muse Glimmer
1.5 30B, up to 131,072. A DFlash2 draft speeds each up: greedy output stays the
same, sampled output as likely as without. `splash serve` answers an
OpenAI-compatible API with them (chat and text completions, whole or streamed,
tool calls; pictures with Muse Glimmer and its projector), one request at a time.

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
