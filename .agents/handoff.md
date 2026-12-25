# Handoff

- **Date:** 2026-12-25
- **Plan:** `.agents/plans/2026-12-19-rust-port/plan.md` (phases; local only), with one file a phase beside it.

## Goal

Objective 1 is met but for its decode speed. The bar stays: 100 tok/s, and above splash-m1's 83.6 (user, 2026-12-25). Next (the user said go, 2026-12-25, in a new session on autopilot): first `m6_needle`, not run since the tree changed the sparse attention's row kernel; then the cost of a cycle, from the Q8_0 projections: "Later levers" of `.agents/plans/2026-12-25-exact-tree/plan.md`. About 43 ms a cycle for 3.46 tokens today; 83.6 needs under 41, 100 needs under 35.

## State

- P7 is finished: coding, maths, tool calls, refusals and Italian equal within noise of splash-m1 on 720 answers a server, the 20 judged briefs too (`p7-quality.md`, `.agents/autopilot/2026-12-24-p7-quality/report.md`). The harness is `scripts/oracle/quality/`; its answers stay in `testdata/oracle/quality/`, so a rerun of ours alone compares with splash-m1's kept ones.
- P3 to P6 are finished, but for P5's speed: 80.6 tok/s mean greedy on the 20 oracle prompts, 45.6 at 4K, 45.8 at 8K, 74.2 sampled (36 without the draft; splash-m1 83.6, goal 100).
- Speed levers done on 2026-12-25: the draft's head over part of the vocabulary, and the exact tree of guesses (a spine with a spare beside each guess; tokens still those without the draft). Tokens a cycle 3.46, splash-m1 3.72.
- The larger lever left is the cycle: 8 rows about 45 ms with the draft. GPU ms by kernel (`m6_profile`): experts about 17, the other Q8_0 projections about 16 at half the memory bandwidth, about 650 small dispatches 5-6, draft 3, GDN 3, head 2. `CYCLE_COSTS` must follow when a step's cost changes, and with it the chances in the tests of `speculation.rs`.
- Exact mode (`RowMode::Independent`) is the default of `generate` and `serve`: a row's bits do not depend on its step's other rows (`m6_rows`). The oracle tests keep `RowMode::Shared`, equal to upstream.
- `splash serve` answers one request at a time and goes on from the last prompt's states. LLMBar has not started it yet: its settings are the user's.
- The whole suite with the ignored tests takes about 95 min; the long ones are `m6_teacher` (31 min), `m6_needle` (29) and `m6_prefill` (10). `Model::load` takes about 27 GB: one model at a time, LLMBar's included.

Not investigated:

- A residual against the tool above 1024 prompt rows (mean about 1e-4, max 8.9e-4); bit-identical at the lengths tried up to 1024.
- One-row steps drift from the tool, on dense texts too; two lanes in one step have a mean error of 0.22.
- The 6.4e-3 state error of one head of layer 0 (`tests/m6_gdn.rs`), within its bound.
- `blk.40` (the MTP block; its attention and MoE tensors are Q5_K) is not covered.

.:
- Branch: dev, ahead of `main` (f4723a7) by the draft head (ea877ea) and the tree; both on GitHub at 400cacc: pushing is left to the user
- Uncommitted: nothing

reference/ clones: untouched, clean.
