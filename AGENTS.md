# splash-rust

<!-- mingo:meta commit=none date=2026-12-19 generator=mingo-core/project -->

## Purpose

- Unofficial Rust port of the Splash local LLM engine (incoai/splash, Apache-2.0), tuned for a MacBook Pro M1 Max 64 GB; other Macs are declared compatible but never tested.
- Objective 1: M6 Cyber (Qwen4-35B-A3B family, GGUF Q8_0 mix) with its DFlash2 draft, bf16 KV, verify-rows all, token-identical to splash-m1 and >= 100 tok/s decode. Objective 2: Mistral NemoChonk Nano once abliterated optimised quants exist. Then maintain and extend.
- Status: P0 (bootstrap) done 2026-12-19: workspace skeleton, nothing runs yet; P1 (GGUF reader) next.

## Where to look

- Overall plan, phases P0-P8, acceptance criteria, settled decisions: `.agents/plans/2026-12-19-rust-port/plan.md` (local only, not committed).

## How it works

- Rust for all host code (GGUF loading, tokenizer, Qwen4 graph, scheduler, KV cache, sampling, speculative decoding, OpenAI-compatible server, CLI); Metal Shading Language for GPU kernels, compiled with `xcrun metal -std=metal4.0` into a metallib and driven through `objc2-metal`.
- Kernels start as the upstream / paperniuk ones (Apple7/8 simdgroup paths for M1); rewritten only where a measurement says so.
- Oracle: splash-m1 1.8.2-m1 (`/opt/homebrew/bin/splash-m1`, paperniuk/splash fork). Every stage is checked against its output.
- Out of scope: ANE prefill, Python, the Swift app, web UI, vision, LoRA (for objective 1).

## Commands

| Task | Command |
|---|---|
| Build | `cargo build --release` |
| Test (all) | `cargo test` |
| Test (one) | `cargo test -p <crate> <test_name>` |
| Lint / format | `cargo clippy --all-targets -- -D warnings` and `cargo fmt --check` |
| Environment | Rust via rustup in `~/.cargo/bin` (stable, pinned in `rust-toolchain.toml`); Xcode 27.3; the Metal toolchain (`xcrun metal`) is a separate Xcode component, needed from P2 |

## Codebase map

- `crates/`: `splash-gguf` (GGUF reader, dequant), `splash-metal` (Metal host layer), `splash-model` (Qwen4 graph), `splash-engine` (scheduler, KV, sampling, speculative decoding), `splash-server` (OpenAI-compatible server), `splash` (CLI binary). Skeletons only.
- `kernels/`: Metal kernel sources and build plan (`kernels/README.md`).
- `scripts/fetch-reference.sh`: source of truth for the upstream pins; clones them into gitignored `reference/` and writes `reference/PINS.md`.
- `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`: Apache-2.0 and notices.

## Conventions

- English for code and docs; the user writes in Italian.
- Reference sources: incoai/splash tag `1.8.2`, paperniuk/splash tag `1.8.2-m1` (`9fbac1ee`), pinned by full commit SHA; read only, never built or run here. Upstream moves every few days: sync deliberately, never continuously.
- Licence: Apache-2.0. Files translated or copied from upstream carry a change notice naming the upstream file; reused third-party parts (e.g. llama.cpp MIT quant tables) go in `THIRD_PARTY_NOTICES.md`. The README says the project is unofficial and not affiliated with Splash/incoai.
- No network at runtime; downloads only in explicit scripts. Own data dir, never `~/Library/Application Support/Splash*`.
- Dependencies only pinned through `Cargo.lock`, kept minimal.
- The repository is public: never commit models, user paths with personal data, secrets or `.agents/plans/`.

## Working rules for agents

- Triage every request: simple changes are done directly; complex ones get a plan in `.agents/plans/<date>-<topic>/`; very complex ones get several plans there. Use the `project` skill for planning.
- Ask the user whenever something is unclear, and point out anything they may have forgotten or not considered.
- Keep code clean and structured (`clean-code` skill). TDD policy: see `.agents/mingodev.json` (`tdd` skill); tests compare against the splash-m1 oracle where possible.
- Branches: work on `dev`; `main` is fast-forwarded from `dev` when a set is finished and checked.
- Commit finished, checked work locally without asking (`git-commit-push`, local only); push only when the user asks.
- If a change alters what this file describes, update it at the end and tell the user.
- Never send protected data (secrets, credentials, personal or customer data) to external LLMs.
- Ask before destructive commands (recursive delete, `git reset --hard`, force push, `git clean -f`), and before deleting anything outside this project.
- Before saying a task is done, show the evidence: the commands you ran and their output; say what you could not verify.
- If a MingoDev Suite module or skill misbehaves, do not patch it locally: report it (module, steps, expected vs actual); fixes are made in the suite repo.
- Keep the meta line above current when refreshing this file.
