# Handoff

- **Date:** 2026-12-19
- **Plan:** `.agents/plans/2026-12-19-rust-port/plan.md` (local only, gitignored)

## Goal

Unofficial Rust port of Splash for the M1 Max 64 GB. Objective 1: M6 Cyber (Qwen4-35B-A3B GGUF) with its DFlash2 draft, bf16 KV and verify-rows all, token-identical to splash-m1 1.8.2-m1, at least 100 tok/s decode. Objective 2: Mistral NemoChonk Nano, once abliterated optimised quants exist.

## State

- Decisions settled with the user (the plan's *Open decisions* section):
  - The M1 reference is paperniuk/splash 1.8.2-m1 (`9fbac1ee`). timlikesai/splash-m1 is a stale fork stuck at 1.4.0-m1 and is not used.
  - Rust for all host code; Metal Shading Language for kernels, reused from upstream and paperniuk first.
  - The server is in Rust from the start, with no Python.
  - ANE prefill is out of scope.
- Project renamed from splash-next to splash-rust, both on GitHub (`Mingo07-dev/splash-rust`, public) and for the local folder.
- Suite initialised:
  - Files: `AGENTS.md`, `CLAUDE.md`, `.agents/mingodev.json` (TDD on, auto-local commits, `commitPlans: false`), `.agents/TODO.md`, `.gitignore`.
  - Committed on `main` (`63e9a1c`). `dev` was created from it and is the working branch. Nothing has been pushed.
- Rust stable 1.100.1 is installed with rustup (`~/.cargo/bin`, with clippy and rustfmt). Xcode 27.3 and `xcrun metal` are present.
- The `mingo project setup` toolchain step is deferred: there is no `Cargo.toml` yet, so no language is detected. The `product/` folder it offered was skipped because an engine does not need it.
- Research notes from upstream (incoai 1.8.2, about 134k lines of production C++/ObjC++/Metal):
  - Main areas: `runtime/model` (41k lines), `runtime/engine` (36k), `runtime/metal` + `runtime/ops` (48k), `server` (23k, Python).
  - paperniuk's M1 changes: the GPU family gate lowered from 9 to 7; simdgroup-matrix kernels (`moe_gguf_mma.metal`, `gguf_linear_mma.metal`, `*_sgf.h`); bounded prefill (command buffers of 2 s or less).
  - Kernel selection reference: `dev/tests/engine/kernel_selection_golden.txt`.
  - NemoChonk is not supported anywhere: it needs a new model graph.
  - The licences are all Apache-2.0. `THIRD_PARTY_NOTICES` must be carried for reused llama.cpp quant tables.

## Next step

Run phase P0 from the plan:
- a Cargo workspace (crates `splash-gguf`, `splash-metal`, `splash-model`, `splash-engine`, `splash-server`, `splash`) with `rust-toolchain.toml` and `Cargo.lock`;
- `scripts/fetch-reference.sh`, which clones the two pinned tags into the gitignored `reference/` and checks their SHAs, plus `reference/PINS.md`;
- `kernels/` with the build plan;
- `LICENSE`, `NOTICE` and `THIRD_PARTY_NOTICES.md`;
- `README.md`.

P0 is done when `cargo build`, `cargo test`, clippy with `-D warnings` and `cargo fmt --check` all pass. Then rerun `mingo project setup` for Rust, update `AGENTS.md` (codebase map, meta line), commit on `dev`, and write the P1 plan (`p1-gguf.md`) after reading only the header and metadata of the M6 GGUF.

## Open questions

- none

## Files touched

- `AGENTS.md` — project context, commands, conventions and rules (new).
- `CLAUDE.md` — `@AGENTS.md` pointer (new).
- `.agents/mingodev.json` — suite settings (new).
- `.agents/TODO.md` — reminder for objective 2, NemoChonk (new).
- `.gitignore` — excludes target, reference, plans, models and metallibs (new).
- `.agents/plans/2026-12-19-rust-port/plan.md` — full plan with phases P0–P8 and the settled decisions (local only).
