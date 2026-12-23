# Handoff

- **Date:** 2026-12-23
- **Plan:** `.agents/plans/2026-12-19-rust-port/p3-qwen4-decode.md` (P3, local only)

## Goal

P3: the Qwen4 graph and greedy decode of M6 Cyber on the M1 Max GPU, checked against splash-m1 1.8.2-m1 through upstream's teacher-logits tool (decisions D1-D3 in the plan).

## State

- P3 step 0 (decode oracles, `d25face`), S1 (weights and op kernels, `d2088a4`), S2 (GDN layer, `a216e83`) and S3 (attention layer and KV, `c4e6cd1`) are done.
- P3 S4 (MoE layer) is done, in `crates/splash-model` and `crates/splash-metal`.
  - `ops/moe.rs` (`MoePlan`, `MoeScratch`, `moe_route`, `moe_experts`, `moe_combine`), `qwen4/layers/moe.rs` (`MoeLayer::decode`), `reference/moe.rs`, `tests/m6_moe.rs`.
  - `Dispatch::addressed`: buffers bound as one table of GPU addresses after the params; the encoder makes them resident.
  - The expert layout (256 experts as one projection) is confirmed by the routed experts' outputs.
  - Tested on layers 0, 8, 24 and 36, which have every format mix of the 40 layers, from 1 to 64 rows. The `_mixed` gate/up pass, which M6 never takes, is tested with layer 8's gate and layer 24's up.
  - The top-8 ids match the CPU exactly. Expert outputs are at most 2.4e-3 off (bound 4e-3) against weights rounded to half, as the kernels multiply them; against exact weights up to 7.2e-3.
  - Where a route lies in the tiles varies between runs (atomic cursors in `moe_group_routes`); selection, weights and outputs do not.
- `cargo test --workspace --release -- --include-ignored`: 154 passed, 0 failed; clippy and fmt clean.
- Not covered: `blk.40` (the MTP block; its attention and MoE tensors are Q5_K).
- Not proved since S2: that the 6.4e-3 state error of one head of layer 0 is a single bf16 rounding of its beta (`tests/m6_gdn.rs`). S4's finding suggests testing weights in half there too.
- The suite's rustfmt hook checks with edition 2021 and reports false differences; the project is edition 2024 and `cargo fmt --check` is the authority. Not reported to Mingo-Suite yet (offered to the user).
- No local model is running.
- Open TODO items: 2 (Remember: objective 2 quants, P10 kernels and sparsity).

.:
- Branch: dev, nothing pushed this session
- Last commit: the S4 commit, followed by this handoff's
- Uncommitted: none

reference/ clones: untouched, clean.

## Next step

P3 S5 (full stack, plan step 5): `graph.rs` with the PLE at layer 1 (hash, gather, gate, conv), the 40 layers with upstream's `combines`/`defersCombine` folding, graph splits between layers, final mix and head. Check layers 0-3 against the CPU reference, then the final logits of a 1-token prompt. `moe_combine` now adds to a buffer of zeros; the folding needs a residual there. Read the matching part of `research-p3-decode.md` first.

## Open questions

- Before P5: what "token-identical to splash-m1" should mean, since splash-m1's own greedy output depends on its decode path with the draft (182 of 4,972 rows are not its target's argmax). Either match that path, numerics included, or require our speculative output to equal our target-only greedy and compare with splash-m1 up to its deviations. See "Oracle findings" in the P3 plan.
- Still not acted on: `mingo project setup --apply` (checkers for javascript, shell and swift, the dependency scanner).
