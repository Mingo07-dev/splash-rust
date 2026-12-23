# Handoff

- **Date:** 2026-12-23
- **Plan:** `.agents/plans/2026-12-19-rust-port/p3-qwen4-decode.md` (P3, local only)

## Goal

P3: the Qwen4 graph and greedy decode of M6 Cyber on the M1 Max GPU, checked against splash-m1 1.8.2-m1 through upstream's teacher-logits tool (decisions D1-D3 in the plan).

## State

- P3 step 0 (decode oracles, `d25face`), S1 (weights and op kernels, `d2088a4`) and S2 (GDN layer, `a216e83`) are done.
- P3 S3 (attention layer and KV) is done, in `crates/splash-model` and `crates/splash-metal`.
  - `ops/{attention,indexer}.rs`, `qwen4/kv.rs` (`KvStates`: `step`, `accept`), `qwen4/layers/attention.rs` (`AttentionLayer`, `AttentionLayerScratch`), `reference/attention.rs` (CPU attention).
  - KV pages are reached by GPU address only: `CommandGraph::reach` lists them and the encoder calls `useResource`.
  - Partial slots count per KV head; a lane's `first_slot` advances by tiles x KV heads x splits. Without the KV heads the lanes overlapped and the output varied from run to run.
  - `KvStates` refuses non-chain paths and more than 2048 tokens (tree verify and sparse attention come later).
  - A projection takes at most 32 rows in all, over every lane.
  - `cargo test --workspace --release -- --include-ignored`: 144 passed, 0 failed; clippy and fmt clean. Worst errors against the CPU: hidden 4.45e-3, keys 7.2e-4 (bounds 1e-2 in `tests/m6_attention.rs`).
  - Not covered: `blk.40`, whose attention tensors are Q5_K; only layers 3, 7 and 11 are run.
- Not proved since S2: that the 6.4e-3 state error of one head of layer 0 is a single bf16 rounding of its beta (`tests/m6_gdn.rs`).
- Left for S4: experts load as one projection of the 256 experts' rows; the layout is not yet checked against `ImageBuilder::expertPlanes` (`R/model/GgufImage.cpp:1212`).
- The suite's rustfmt hook checks with edition 2021 and reports false differences; the project is edition 2024 and `cargo fmt --check` is the authority. Not reported to Mingo-Suite yet (offered to the user).
- No local model is running.
- Open TODO items: 2 (Remember: objective 2 quants, P10 kernels and sparsity).

.:
- Branch: dev, nothing pushed this session
- Last commit: the S3 commit, followed by this handoff's
- Uncommitted: none

reference/ clones: untouched, clean.

## Next step

P3 S4 (MoE layer, plan step 4): `layers/moe.rs` with router, `moe_route_select_f32`, group, gather, gate_up/down (or chained) passes with upstream's tile plan, shared expert and combine, all experts resident; bool function constants in `splash-metal`. The top-8 ids must match the CPU reference exactly, the outputs within bf16 tolerance. Read the MoE part of `research-p3-decode.md` first, and check the expert layout before anything else.

## Open questions

- Before P5: what "token-identical to splash-m1" should mean, since splash-m1's own greedy output depends on its decode path with the draft (182 of 4,972 rows are not its target's argmax). Either match that path, numerics included, or require our speculative output to equal our target-only greedy and compare with splash-m1 up to its deviations. See "Oracle findings" in the P3 plan.
- Still not acted on: `mingo project setup --apply` (checkers for javascript, shell and swift, the dependency scanner).
