# Handoff

- **Date:** 2026-12-24
- **Plan:** `.agents/plans/2026-12-19-rust-port/plan.md` (phases; local only), with one file a phase beside it.

## Goal

P7: the quality harness (coding, maths, tool calls, refusals) against splash-m1, results equal within noise; it closes objective 1. Before or after it, the speed levers left from P5.

## State

- P3 to P6 are finished, but for P5's speed: 75 tok/s mean greedy on the 20 oracle prompts (70 sampled, 35 without the draft; splash-m1 83.6, goal 100). The run's report: `.agents/autopilot/2026-12-24-p4-to-p6/report.md`.
- Speed levers left, in `p5-draft.md`'s decisions log: the one-row attention tile past 2K tokens (designed as "lever E"; 7.5-10 ms a cycle at 6000 tokens, nothing on the short prompts); narrower linear tiles (about 4 %). `CYCLE_COSTS` must follow when a step's cost changes.
- Exact mode (`RowMode::Independent`) is the default of `generate` and `serve`: a row's bits do not depend on its step's other rows (`m6_rows`). The oracle tests keep `RowMode::Shared`, equal to upstream.
- `splash serve` answers one request at a time and goes on from the last prompt's states. LLMBar has not started it yet: its settings are the user's.
- The whole suite with the ignored tests takes about 95 min; the long ones are `m6_teacher` (31 min), `m6_needle` (29) and `m6_prefill` (10). `Model::load` takes about 27 GB: one model at a time, LLMBar's included.

Not investigated:

- A residual against the tool above 1024 prompt rows (mean about 1e-4, max 8.9e-4); bit-identical at the lengths tried up to 1024.
- One-row steps drift from the tool, on dense texts too; two lanes in one step have a mean error of 0.22.
- The 6.4e-3 state error of one head of layer 0 (`tests/m6_gdn.rs`), within its bound.
- `blk.40` (the MTP block; its attention and MoE tensors are Q5_K) is not covered.

.:
- Branch: dev; `main` is fast-forwarded to it locally, nothing pushed
- Uncommitted: nothing

reference/ clones: untouched, clean.
