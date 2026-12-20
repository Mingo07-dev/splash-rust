# Handoff

- **Date:** 2026-12-20
- **Plans:** `.agents/plans/2026-12-19-rust-port/plan.md` (phases P0-P8), `p3-qwen4-decode.md` (P3, approved, next: step 0), `research-p3-decode.md` (upstream Qwen4 decode path with file:line citations); `p1-gguf.md`, `p2-metal.md` done. Local only, gitignored.

## Goal

Unofficial Rust port of Splash for the M1 Max 64 GB. Objective 1: M6 Cyber (Qwen4-35B-A3B GGUF) with its DFlash2 draft, bf16 KV and verify-rows all, token-identical to splash-m1 1.8.2-m1, at least 100 tok/s decode. Objective 2: Mistral NemoChonk Nano (see `.agents/TODO.md`).

## State

- P0, P1 and P2 are done.
  - `main` is fast-forwarded to `9562361` (the P2 clean-code pass). `dev` is two docs commits ahead.
  - Nothing has been pushed: the remote has no branches.
- The last check was run after the last code edit, with `SPLASH_RUST_M6_GGUF=~/models/qwen4-m6/M6-cyber-Q8_0-mix.gguf`:
  - `cargo test --workspace --release -- --include-ignored` passed, all oracles and GPU tests included;
  - clippy `-D warnings` and `cargo fmt --check` were clean.
- P3 is planned but not started.
  - The plan has 8 steps: step 0 (prerequisites), then slices S1-S7: weights and op kernels, a GDN layer, an attention layer with paged KV, the MoE layer, the full stack, the decode loop with the `splash generate` CLI, and the 20 × 256 acceptance.
  - Main research findings:
    - Qwen4 adds 4-stream hyper-connections, the QSA indexer on the 10 attention layers, and the PLE n-gram embedding at layer 1.
    - Splash decode is the row-generic prefill/verify graph.
    - On Apple7/8 the kernel variants are chosen by `KernelSelection`/`KernelCalibration`, which must be ported faithfully.
- User decisions, 2026-12-20, recorded in the plan:
  - D1: build only the upstream `teacher-logits` tool, by a script in `scripts/oracle/`. AGENTS.md records this exception.
  - D2: try splash-m1 on M6 without the draft. If that works, P3 demands strict 256-token identity; else strict identity moves to P5.
  - D3: the graph is row-generic, and prompts are prefilled with splash-m1's chunking.
- Environment notes:
  - cargo is in `~/.cargo/bin`, not on the agent shell's PATH.
  - LLMBar runs splash-m1 with the draft and `--max-cache-disk 0 --verify-rows all --kv-format bf16`. It idle-stops after 30 min. Restart it with one chat request to loopback port 8080, reading the API key from its `settings.json` at call time and never printing it.
- Local Qwen (provider `llama`) is allowed for all splash-rust work. Use the guide-local-model skill.
  - `--write` needs whole-file answers.
  - The user's rule: Qwen fix rounds rather than hand fixes, except one-token slips.
- Open TODO items: 1 (objective 2, waiting for quants).

## Next step

P3 step 0, in `p3-qwen4-decode.md`:
1. The cold run without the draft. Ask before changing the LLMBar profile or starting splash-m1 by hand. If it works, extend `scripts/oracle/dump_tokens.py` to 20 prompts × 256 tokens.
2. `scripts/oracle/build-teacher-logits.sh` and a dump script.
3. Write upstream's prefill chunking for short prompts into the plan.
4. Measure the PLE table and the `alignUp` constant.

## Open questions

- `mingo project setup --apply` has not been run. It cannot apply items selectively: it would install osv-scanner (about 56 MB) and create `product/`. Ask the user first.

## Files touched this session

- `crates/splash-metal/src/{device,lib,submit}.rs`: removed the unused `SharedDevice` alias, imported `Plain`, and derived `Default` for `CommandReport`.
- `crates/splash-metal/tests/{gpu_round_trip,m6_q8_0_matvec}.rs`: now built only on macOS aarch64.
- `AGENTS.md`: status line now says P2 done, P3 next; added the `teacher-logits` build exception.
- `.agents/handoff.md`: this file.
- Local and gitignored: `p2-metal.md` (done), `plan.md` (status), and the new `p3-qwen4-decode.md` and `research-p3-decode.md`.
- `crates/splash-metal/Cargo.toml` and `Cargo.lock`: changed in `a71221e` (P2 step 6, `splash-gguf` dev-dependency), not this session.
