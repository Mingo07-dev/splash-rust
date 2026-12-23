# Handoff

- **Date:** 2026-12-23
- **Plan:** `.agents/plans/2026-12-19-rust-port/p3-qwen4-decode.md` (P3, local only)

## Goal

P3: the Qwen4 graph and greedy decode of M6 Cyber on the M1 Max GPU, checked against splash-m1 1.8.2-m1 through upstream's teacher-logits tool (decisions D1-D3 in the plan).

## State

- P3 step 0 (decode oracles in `testdata/oracle/decode/`) is done (`d25face`).
- P3 S1 (weights and op kernels) is done (`d2088a4`).
- P3 S2 (GDN layer) is done, in `crates/splash-model` and `crates/splash-metal`.
  - `ops/{block,gdn}.rs`, `qwen4/state.rs` (`GdnStates`: two cells per lane, `step`, `accept`), `qwen4/layers/gdn.rs` (`GdnLayer`, `GdnScratch`), `reference/gdn.rs` (CPU recurrence).
  - The S2 leftovers of S1 are settled: F16 weights take the MMA tile from 3 rows on, and `Capabilities.gpu_cores` comes from the IORegistry.
  - `Target.columns` is the stride of a projection's rows, and `scratch_size` takes it too. The packed GDN row has 12352 columns, 12544 apart; scratch sized by the outputs overflowed and gave a varying last row.
  - `cargo test --workspace --release -- --include-ignored`: 130 passed, 0 failed; `m6_gdn` passed 15 more runs in a row; clippy and fmt clean.
  - Not proved: that the 6.4e-3 state error of one head of layer 0 is a single bf16 rounding of its beta (bound 1e-2 in `tests/m6_gdn.rs`).
- Left for S4: experts load as one projection of the 256 experts' rows; the layout is not yet checked against `ImageBuilder::expertPlanes` (`R/model/GgufImage.cpp:1212`).
- The suite's rustfmt hook checks with edition 2021 and reports false differences; the project is edition 2024 and `cargo fmt --check` is the authority. Not reported to Mingo-Suite yet (offered to the user).
- No local model is running.
- Open TODO items: 2 (Remember: objective 2 quants, P10 kernels and sparsity).

.:
- Branch: dev, nothing pushed this session
- Last commit: the S2 commit, which includes this handoff
- Uncommitted: none

reference/incoai-splash-1.8.2:
- Detached at dc47951, clean.

reference/paperniuk-splash-1.8.2-m1:
- Detached at 9fbac1e, clean.

## Next step

P3 S3 (attention layer and KV, plan step 3): `layers/{attention,indexer}.rs`, `blk.3` with bf16 paged KV (32-token pages, upstream's in-page offsets, one extent, identity page table), QKV store and commit, dense attention with the gate, pooled indexer keys. Check against the CPU attention over positions 1..80, which crosses two page boundaries. Read the attention part of `research-p3-decode.md` first. Upstream's packed attention row has no padding (`R/ops/PagedAttention.cpp:191`).

## Open questions

- Before P5: what "token-identical to splash-m1" should mean, since splash-m1's own greedy output depends on its decode path with the draft (182 of 4,972 rows are not its target's argmax). Either match that path, numerics included, or require our speculative output to equal our target-only greedy and compare with splash-m1 up to its deviations. See "Oracle findings" in the P3 plan.
- Still not acted on: `mingo project setup --apply` (checkers for javascript, shell and swift, the dependency scanner).

## Files touched

.:
- .agents/handoff.md: this handoff.
- AGENTS.md: status line (S2 done, S3 next) and the `splash-model` entry of the codebase map.
- crates/splash-metal/: `gpu_cores.rs`, `device.rs` and its test.
- crates/splash-model/src/: the files above, plus `ops/linear.rs` and `selection.rs` (F16 tile, strides, tables).
- crates/splash-model/tests/: `m6_gdn.rs`, `common/` (helpers moved out of `m6_ops.rs`), `m6_ops.rs`.
- The P3 plan (local only): S2 marked done.

reference/incoai-splash-1.8.2:
- untouched.

reference/paperniuk-splash-1.8.2-m1:
- untouched.
