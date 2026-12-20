# Handoff

- **Date:** 2026-12-20
- **Plans:** `.agents/plans/2026-12-19-rust-port/plan.md` (phases P0–P8), `p1-gguf.md` (done), `p2-metal.md` (P2, in progress, with a Progress section); local only, gitignored.

## Goal

Unofficial Rust port of Splash for the M1 Max 64 GB. Objective 1: M6 Cyber (Qwen4-35B-A3B GGUF) with its DFlash2 draft, bf16 KV and verify-rows all, token-identical to splash-m1 1.8.2-m1, at least 100 tok/s decode. Objective 2: Mistral NemoChonk Nano (see `.agents/TODO.md`).

## State

- P0 and P1 done; the P1 cleanup is in `5e515b1`. `main` is at `f64480b`. Nothing has been pushed: the remote has no branches yet.
- P2 so far, on `dev`:
  - `878d9ad`: all paperniuk `1.8.2-m1` production kernels are copied into `kernels/src/metal` (138 files, each with a provenance notice).
    - `scripts/import-kernels.sh` re-imports them and checks the pinned commit.
    - `crates/splash-metal/build.rs` compiles them in parallel with `-std=metal4.0 -O3 -Werror` into `OUT_DIR/splash.metallib` (210 MB, clean build about 1.5 min, debug and release each build their own) and exports `SPLASH_METALLIB`.
    - The new upstream notices (oMLX, Looped Qwen, FITQ) are in `THIRD_PARTY_NOTICES.md`.
  - `5ca51f9`: the host layer over objc2-metal 0.3.2:
    - `device.rs`: `Device`, `Capabilities`, a pipeline cache keyed by `PipelineKey` (name + uint function constants).
    - `buffer.rs`: `Buffer`, Shared/Private storage, range-checked views, `write`/`read` of `Plain` types.
    - `graph.rs`: `CommandGraph` of `Dispatch`es. Buffers bind at 0..n and params at n via setBytes. The grid is either threadgroups or indirect (3×u32).
    - `submit.rs`: `Device::run`/`submit` validates first, then splits into command buffers of `dispatches_per_buffer` (default 256). It attaches the completion handler before commit (Metal aborts otherwise), waits with a timeout (default 120 s) and returns a `CommandReport` with GPU times.
    - `error.rs`: `MetalError`.
    - `tests/gpu_round_trip.rs` has 6 GPU tests on `copy_rows_bf16`: strided copy, views, a chained private buffer across 4 command buffers, an indirect grid, and typed errors.
- Last check (after the last edit):
  - `cargo test --workspace --release` passed;
  - `cargo clippy --all-targets -- -D warnings` was clean;
  - `cargo fmt --check` was ok;
  - `mingo scan --staged` found nothing.
  - The M6 oracle tests (`--include-ignored`) were not re-run this session; no P1 code changed.
- Local Qwen is allowed for all splash-rust work. See the guide-local-model skill. The engine is splash-m1 through LLMBar, never llama.cpp. LLMBar idle-stops after 30 min: restart it with one chat request to loopback port 8080, reading the API key from `~/Library/Application Support/LLMBar/settings.json` at call time and never printing it.
  - Qwen `--write` needs whole-file answers.
  - The user's rule: Qwen fix rounds rather than hand fixes, except one-token slips.
  - The host layer was written by hand, because a brief would have needed most of the objc2-metal API.

## Next step

1. P2 step 6 (b): a Q8_0 `gguf_linear` matvec round trip.
   - Read `kernels/src/metal/abi/Gguf.h` and `kernels/src/metal/kernels/shared/gguf_linear.metal` for the kernel name, function constants and params struct.
   - Run it on a real M6 Q8_0 tensor (`#[ignore]`, behind `SPLASH_RUST_M6_GGUF`) and compare with `splash_gguf` CPU dequant plus an f32 matvec, within the kernel's precision.
   - Bool function constants (e.g. `kMoeStagedOnly`, index 6) are not supported yet: add them to `PipelineKey` when a kernel needs them.
2. P2 step 7: clean-code pass on `splash-metal`, check `p2-metal.md` "Done when", then fast-forward `main` from `dev` (ask before any push).
3. P3 per `plan.md`.

## Open questions

- `mingo project setup --apply` has not been run: it cannot apply items selectively, and it would install osv-scanner (about 56 MB) and create `product/`. Ask the user first.

## Files touched this session

- New: `scripts/import-kernels.sh`, `kernels/src/metal/**`, `crates/splash-metal/build.rs`, `crates/splash-metal/src/{buffer,device,error,graph,submit}.rs`, `crates/splash-metal/tests/gpu_round_trip.rs`, `.agents/plans/2026-12-19-rust-port/p2-metal.md`.
- Changed: `kernels/README.md`, `THIRD_PARTY_NOTICES.md`, `.agents/TODO.md`, `crates/splash-metal/{Cargo.toml,src/lib.rs}`, `Cargo.lock`, `AGENTS.md`.
