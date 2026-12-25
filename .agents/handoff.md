# Handoff

- **Date:** 2026-12-25
- **Plan:** `.agents/plans/2026-12-19-rust-port/plan.md` (phases; local only), with one file a phase beside it.

## Goal

Objective 1 is met but for the 100 tok/s: decode is above splash-m1 (91.7 against 83.6 on the 20 oracle texts) since 2026-12-25. Missing for 100: about 3 ms of a 37.8 ms cycle, or 3.78 tokens a step instead of 3.49. Every lever of `.agents/plans/2026-12-25-cycle-cost/plan.md` is measured (its "Results"); what is left there is better chances of the guesses, not a cheaper rule. Proposed next, not started: the MTP head as the draft at 4K-8K (gains there only).

## State

- P7 is finished: coding, maths, tool calls, refusals and Italian equal within noise of splash-m1 on 720 answers a server, the 20 judged briefs too (`p7-quality.md`, `.agents/autopilot/2026-12-24-p7-quality/report.md`). The harness is `scripts/oracle/quality/`; its answers stay in `testdata/oracle/quality/`, so a rerun of ours alone compares with splash-m1's kept ones.
- P3 to P6 are finished, but for P5's speed: 91.7 tok/s mean greedy on the 20 oracle prompts, 56.0 at 4K, 46.3 at 8K, 82.0 sampled (41.9 without the draft; splash-m1 83.6, goal 100).
- Speed levers done on 2026-12-25: the draft's head over part of the vocabulary, the exact tree of guesses, then cheaper cycles: a wide tile for the long projections, fused hyper-connections, MoE rows read in place and one pass for its route, the GDN spine in 16 SIMD groups, the GPU started on the first two layers while the host puts the rest together (`FIRST_LAYERS`).
- `CYCLE_COSTS` are medians of whole cycles (27.4 ms for 1 row, 41.3 for 8). They must follow when a step's cost changes, and with them the chances in the tests of `speculation.rs`.
- Exact mode (`RowMode::Independent`) is the default of `generate` and `serve`: a row's bits do not depend on its step's other rows (`m6_rows`). The oracle tests keep `RowMode::Shared`, equal to upstream.
- `splash serve` answers one request at a time and goes on from the last prompt's states. LLMBar has not started it yet: its settings are the user's.
- The whole suite with the ignored tests takes about 95 min; the long ones are `m6_teacher` (31 min), `m6_needle` (29) and `m6_prefill` (10). `Model::load` takes about 27 GB: one model at a time, LLMBar's included.

Not investigated:

- A residual against the tool above 1024 prompt rows (mean about 1e-4, max 8.9e-4); bit-identical at the lengths tried up to 1024.
- One-row steps drift from the tool, on dense texts too; two lanes in one step have a mean error of 0.22.
- The 6.4e-3 state error of one head of layer 0 (`tests/m6_gdn.rs`), within its bound.
- `blk.40` (the MTP block; its attention and MoE tensors are Q5_K) is not loaded. Measured offline its first guess is right 69 % of the time at 4K, 64 % at 8K, 80 % on the texts; whether the file has Qwen's weights of 2026-12-07 or older ones is not known.

.:
- Branch: dev and `main` at the same commit, both ahead of GitHub (400cacc): pushing is left to the user
- Uncommitted: nothing

reference/ clones: untouched, clean.
