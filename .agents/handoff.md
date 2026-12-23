# Handoff

- **Date:** 2026-12-23
- **Plan:** `.agents/plans/2026-12-19-rust-port/p3-qwen4-decode.md` (P3, local only)

## Goal

P3: the Qwen4 graph and greedy decode of M6 Cyber on the M1 Max GPU, checked against splash-m1 1.8.2-m1 through upstream's teacher-logits tool (decisions D1-D3 in the plan).

## State

- P3 step 0 (decode oracles in `testdata/oracle/decode/`) is done (`d25face`).
- P3 S1 (weights and op kernels) is done (`d2088a4`), all in `crates/splash-model`.
  - `qwen4/weights.rs`: `WeightLoader` gives the embedding, the head and each layer's weights in GPU buffers.
  - `ops/`: embedding, hyper-connections, RoPE tables, RMS norm, decode projections (1-2 rows column tile, 3-32 register tile), float projection, argmax.
  - `reference.rs`: the same operations in f32 on the CPU, for the tests.
  - `cargo test --workspace --release -- --include-ignored`: 118 passed, 0 failed; clippy and fmt clean. `tests/m6_ops.rs` checks layers 1 and 3 and the head on real M6 rows; two deliberate mutations were caught.
- Left by S1 for later slices (also in the plan):
  - S2: F16 weights have no tile from 3 rows on (`decode_tile` gives None): `ssm_out` in 21 layers, `attn_output` in 7.
  - S2: `splash-metal`'s `Capabilities` lacks the GPU core count that the tile choice takes (IORegistry `gpu-core-count`, `R/metal/MetalBackend.mm:48-75`); the tests pass 32.
  - S4: experts load as one projection of the 256 experts' rows; the layout is not yet checked against `ImageBuilder::expertPlanes` (`R/model/GgufImage.cpp:1212`).
- The suite's rustfmt hook checks with edition 2021 and reports false differences; the project is edition 2024 and `cargo fmt --check` is the authority. Not reported to Mingo-Suite yet (offered to the user).
- No local model is running.
- Open TODO items: 2 (Remember: objective 2 quants, P10 kernels and sparsity).

.:
- Branch: dev, nothing pushed this session
- Last commits (before this handoff's):
  - d2088a4 feat(model): Qwen4 weights and op kernels, checked on M6 rows (P3 S1)
  - fbc81d6 docs(agents): handoff after P3 step 0
  - d25face feat(oracle): decode oracles for P3 from splash-m1 and teacher-logits
- Uncommitted: none

reference/incoai-splash-1.8.2:
- Detached at dc47951, clean.

reference/paperniuk-splash-1.8.2-m1:
- Detached at 9fbac1e, clean.

## Next step

P3 S2 (GDN layer, plan step 2): `layers/gdn.rs` and `state.rs` (two cells per lane, tape, pending path). Run `blk.0` for 16 1-row steps, then one multi-row step; compare state and output with a CPU fp32 recurrence; run twice and require bitwise-equal results. Read the GDN part of `research-p3-decode.md` first, and settle the two S2 items above on the way.

## Open questions

- Before P5: what "token-identical to splash-m1" should mean, since splash-m1's own greedy output depends on its decode path with the draft (182 of 4,972 rows are not its target's argmax). Either match that path, numerics included, or require our speculative output to equal our target-only greedy and compare with splash-m1 up to its deviations. See "Oracle findings" in the P3 plan.
- Still not acted on: `mingo project setup --apply` (checkers for javascript, shell and swift, the dependency scanner).

## Files touched

.:
- .agents/handoff.md: this handoff.
- AGENTS.md: status line (S1 done, S2 next) and the `splash-model` entry of the codebase map.
- Cargo.lock, crates/splash-model/Cargo.toml: dependencies on splash-gguf, splash-metal and thiserror.
- crates/splash-model/src/: `error`, `float`, `quant`, `selection`, `reference`, `ops/`, `qwen4/`; `lib.rs` exports them.
- crates/splash-model/tests/m6_ops.rs: the op tests.
- The P3 plan (local only): S1 marked done, with what it leaves open.

reference/incoai-splash-1.8.2:
- untouched.

reference/paperniuk-splash-1.8.2-m1:
- untouched.
