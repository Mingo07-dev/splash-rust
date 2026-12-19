# Handoff

- **Date:** 2026-12-19
- **Plans:** `.agents/plans/2026-12-19-rust-port/plan.md` (phases P0–P8) and `p1-gguf.md` (current phase); both local only, gitignored.

## Goal

Unofficial Rust port of Splash for the M1 Max 64 GB. Objective 1: M6 Cyber (Qwen4-35B-A3B GGUF) with its DFlash2 draft, bf16 KV and verify-rows all, token-identical to splash-m1 1.8.2-m1, at least 100 tok/s decode. Objective 2: Mistral NemoChonk Nano (see `.agents/TODO.md`).

## State

- P0 done (`5862f49`): Cargo workspace with 6 crates, toolchain pinned to 1.100.1, `scripts/fetch-reference.sh` (pins incoai 1.8.2 `dc47951c…`, paperniuk 1.8.2-m1 `9fbac1ee…` into gitignored `reference/`), `kernels/README.md`, LICENSE/NOTICE/THIRD_PARTY_NOTICES/README.
- Metal toolchain downloaded (Xcode component, 27C47); a test kernel compiles with `-std=metal4.0` and links into a metallib.
- Dequant oracle (`50e499e`): `scripts/fetch-oracle-tools.sh` → gitignored `.venv-oracle/` with gguf 0.19.0 + numpy 2.5.5. `gguf.quants.dequantize` checked on all 8 M6 types (F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL). Never use `GGUFReader` on M6: it reached 17.7 GB RSS. Parse the header ourselves and read only the sampled bytes.
- P1 step 1 done (`7c75822`): `splash-gguf` header and metadata parser (`parse_header`, `Metadata`, `Value`, `GgufError`), 9 unit tests plus an ignored test on the real M6 header (`SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-gguf -- --include-ignored`).
- P1 step 2 done: tensor index (`TensorType` table, offset checks), `GgufFile` mmap with zero-copy `TensorView`, `splash gguf-info <path>`; ignored `m6_tensors` test maps all 912 tensors.
- All checks green: `cargo test`, `cargo clippy --all-targets -- -D warnings`, `cargo fmt --check`, `cargo build --release`. Nothing pushed. `main` is still at `63e9a1c`; fast-forward it when P1 is finished.
- Local Qwen allowed for all splash-rust work (`.agents/mingodev.json` `allowedProviders: ["llama"]`):
  - `mingo llm run --provider llama --model m6-cyber --prompt-file <brief> --file … --write --cwd .`, following the skill `mingo-local-llm:guide-local-model`.
  - The engine is pinned to `llmbar` (`mingo-llama engine llmbar`). LLMBar's M6 profile uses `engine: splash` with `splash-m1`, the DFlash2 draft, bf16 KV and verify-rows all. The user requires splash, never llama.cpp.
  - LLMBar idle-stops after 30 min. Restart it with one chat request to its loopback port 8080, reading the API key from `~/Library/Application Support/LLMBar/settings.json` at call time and never printing it.
  - Step 1 took 8 min of Qwen time and needed 3 small hand fixes. Delegate whole modules, with every signature and test listed in the brief.
- Oracles for steps 5–7: splash-m1 (behind LLMBar) exposes `POST /tokenize` and `POST /apply_template`.

## Next step

P1 step 3 (see `p1-gguf.md`): CPU dequant in `splash-gguf::dequant` for F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, then step 4's bit-exact oracle test, then steps 5–8 (tokenizer, chat template, tokenizer oracle, AGENTS.md update).

Working rule from the user (2026-12-19): send Qwen fix rounds instead of fixing its code by hand (hand fixes only for one-token slips), and end each phase with an optimisation/cleanup pass; a final pass rechecks everything.

## Open questions

- `mingo project setup --apply` is not run: it cannot apply items selectively and would also install osv-scanner (about 56 MB) and create `product/`, which the user skipped. Ask the user before running it.
- Tokenizer: the `tokenizers` crate or our own BPE. Decide in P1 step 5.

## Files touched this session

- New: workspace files, `crates/*`, `scripts/fetch-reference.sh`, `scripts/fetch-oracle-tools.sh`, `kernels/README.md`, `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, `README.md`, `crates/splash-gguf/src/{error,reader,header}.rs`, `crates/splash-gguf/tests/m6_header.rs`.
- Changed: `AGENTS.md` (status, codebase map, Metal note), `.agents/TODO.md` (carry upstream THIRD_PARTY_NOTICES entries), `.agents/mingodev.json`, `.gitignore`.
