# Handoff

- **Date:** 2026-12-20
- **Plans:** `.agents/plans/2026-12-19-rust-port/plan.md` (phases P0–P8) and `p1-gguf.md` (P1, steps 1–8 done); both local only, gitignored.

## Goal

Unofficial Rust port of Splash for the M1 Max 64 GB. Objective 1: M6 Cyber (Qwen4-35B-A3B GGUF) with its DFlash2 draft, bf16 KV and verify-rows all, token-identical to splash-m1 1.8.2-m1, at least 100 tok/s decode. Objective 2: Mistral NemoChonk Nano (see `.agents/TODO.md`).

## State

- P0 done (`5862f49`): workspace, pinned toolchain 1.100.1, `scripts/fetch-reference.sh`, notices, Metal toolchain checked.
- P1 built and matched against its oracles (all on `dev`, nothing pushed; `main` still at `63e9a1c`):
  - `7c75822`, `b8972e9`: `splash-gguf` header/metadata parser, tensor index, mmap `TensorView`, `splash gguf-info <path>`.
  - `9f267f7`, `fc80e3a`: CPU dequant for F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, bit-exact with gguf-py 0.19.0 on the real M6 (`scripts/oracle/dump_dequant.py`, venv from `scripts/fetch-oracle-tools.sh`). Never use `GGUFReader` on M6 (17.7 GB RSS).
  - `57127ef`: `splash-tokenizer` byte-level BPE from GGUF metadata (own BPE + `fancy-regex`, decided 2026-12-20): Qwen4 pre-token regex, ignore_merges, added tokens types 3/4. M6: vocab 248,320, eos 248046, pad 248044, no BOS. 419k tokens encoded in 0.08 s.
  - `215004f`: `ChatTemplate` (minijinja 3.1 + pycompat) with HF `apply_chat_template` semantics: trim/lstrip blocks, Python `json.dumps` `tojson`, `{% generation %}` stripped, `raise_exception`.
  - `4f536f4`: oracle tests against splash-m1: `scripts/oracle/dump_tokens.py` (stdlib, prompts in `scripts/oracle/tokenizer_prompts.json`) calls `POST /tokenize` and `POST /apply-template` through LLMBar on 127.0.0.1:8080 and writes gitignored `testdata/oracle/tokenizer/expected.json`; `tests/m6_oracle.rs` matches 27 texts and 6 chats (856 tokens) exactly.
  - AGENTS.md updated (status, oracle command row, codebase map).
- Last full check: `SPLASH_RUST_M6_GGUF=<path to M6 GGUF> cargo test --workspace --release -- --include-ignored` → 81 passed; clippy `-D warnings`, `cargo fmt --check`, `mingo test` clean.
- Known template gaps (M6 does not hit them): `~` and `|string` print booleans as `true` not Python `True`; no `strftime_now`. Splash's later-system patching and effort aliases (xhigh/high/low/off) belong to the server layer (P7).
- Local Qwen allowed for all splash-rust work (`.agents/mingodev.json` `allowedProviders: ["llama"]`):
  - `mingo llm run --provider llama --model m6-cyber --timeout 1800 --prompt-file <brief> --file … --write --cwd .`, following the skill `mingo-local-llm:guide-local-model`. A whole module took 8–14 min and a few one-token hand fixes.
  - The engine is pinned to `llmbar`; LLMBar's M6 profile uses `engine: splash` with `splash-m1`. The user requires splash, never llama.cpp.
  - LLMBar idle-stops after 30 min. Restart it with one chat request to loopback port 8080, reading the API key from `~/Library/Application Support/LLMBar/settings.json` at call time and never printing it (port 8081 answers 401).

## Next step

1. P1 cleanup pass done (`5e515b1`): gguf-info column widths, dequant/header/tokenizer dedup and splits (Qwen review + fix rounds); 81 tests incl. oracles, clippy, fmt clean. Skipped on purpose: O(1) BPE merge structure, shared Q4_K/Q5_K scale helper.
2. Fast-forward `main` from `dev` once the pass is checked (ask before pushing).
3. P2: Metal host layer (`splash-metal`, `objc2-metal`, metallib build), see `plan.md`. Best started in a new session.

Qwen `--write` needs whole-file answers: end the brief with "you have no tools; for each file `### FILE: <path>` then ONE fenced block, complete file, nothing else". If the answer has extra blocks the parser writes nothing; the file blocks can be cut from `~/.mingodev/llama/answers/<latest>.md`.

Working rule from the user (2026-12-19): send Qwen fix rounds instead of fixing its code by hand (hand fixes only for one-token slips).

## Open questions

- `mingo project setup --apply` is not run: it cannot apply items selectively and would also install osv-scanner (about 56 MB) and create `product/`, which the user skipped. Ask the user before running it.

## Files touched this session

- New: `crates/splash-gguf/src/dequant.rs`, `crates/splash-gguf/tests/m6_dequant_oracle.rs`, `scripts/oracle/dump_dequant.py`, `crates/splash-tokenizer/` (lib, bpe, byte_level, pretokenize, chat_template, error; tests `m6_tokenizer.rs`, `m6_chat_template.rs`, `m6_oracle.rs`), `scripts/oracle/dump_tokens.py`, `scripts/oracle/tokenizer_prompts.json`.
- Changed: root `Cargo.toml`/`Cargo.lock`, `AGENTS.md`, `THIRD_PARTY_NOTICES.md` (llama.cpp MIT), `.agents/TODO.md`.
