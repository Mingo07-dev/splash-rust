# Handoff

- **Date:** 2026-12-24
- **Plan:** `.agents/plans/2026-12-19-rust-port/plan.md` (phases; local only). P3 is finished; its record is `p3-qwen4-decode.md` beside it.

## Goal

P5: the DFlash2 draft and its verify step, our speculative output equal to our own greedy, >= 100 tok/s (`p5-draft.md`); then P6, the OpenAI server (`p6-server.md`). P4 is finished (`p4-long-context.md`).

## State

- P3 is done: S1-S5 (graph), S6 (`bdfec65`, decode loop and `splash generate`), S6b (`a37a9fb`, upstream's prefill path), S7 (`99fbc7c`, free runs).
- Teacher-forced on the 20 oracle texts (4972 rows): the best token of upstream's teacher-logits in every row, mean error at most 6.2e-6.
- Free 1-row runs leave splash-m1's stream at near ties, after 0 to 213 tokens; only `text_count` matches to its end. The step size alone moves our logits as much as the gap to the tool; the kernel that amplifies it was not traced.
- Prefill of 2040 tokens: 730-744 tok/s in one chunk of 2048, 582-591 in chunks of 256. Decode without a draft: about 36 tok/s.
- `Model::prompt` runs only before the first decode step, at most 2048 rows a chunk. Decode steps take at most 16 rows a lane.
- The KV takes several extents (P4 slice 8) and `splash generate` runs to 524,288 tokens, 38.7 GB allocated: every row of the 4096 to 524288 windows has upstream's best token (511 tok/s of prefill at 512K), the needle is found in the middle of 524,160 tokens, and the needle is found at 10, 50 and 90 % of 130,944 tokens (233-247 s; splash-m1 finds it at all three too, 223-244 s).
- Prefill (P4 slice 6): 723-758 / 688 / 633 / 591 tok/s at 2048 / 8192 / 32768 / 131072 (splash-m1 cold: 753-763 / 704-707 / 554-643 / 580); every target met. `Sequence::feed` starts each prompt step while the one before runs (`Device::start`, `Running`); after an error the sequence is of no more use. 30.4 GB allocated at 128K, no swap.
- Sampling (P4 slice 7): penalties, min-p, top-k, top-p, seeded draws on the GPU, checked against a CPU reference (`tests/sampling.rs`, no model); `splash generate` samples by the model's defaults, `--temperature 0` is greedy. The RNG counter follows upstream's cycle shape; seeded identity with splash-m1 is P5's.
- The sparse selection ops (P4 slice 2) are checked on constructed inputs (`tests/selection.rs`, no model needed).
- Past 2051 tokens prompts and decode steps go through the sparse attention (P4 slices 3-4): all 257 rows of the 4096 and 8192 windows, decoded 8 rows a step, have upstream's best token.
- Free one-row greedy runs share 13 (4096) and 11 (8192) of 257 tokens with splash-m1's streams; why they part was not traced.
- A prompt step takes at most 2048 rows (`MAX_PROMPT_ROWS`): the kernels skip more without an error, so `Block::prompt` refuses it.
- `cargo test --workspace --release --no-fail-fast -- --include-ignored` takes about 90 min with the 512K windows (the whole-model tests passed after P4 slice 8; keep `--no-fail-fast`: a failure hides the binaries after it). clippy and fmt clean.
- `Model::load` takes about 27 GB: one `#[test]` a binary that loads it, and no local model running meanwhile. None is running now.

Not investigated:

- A residual against the tool above 1024 prompt rows (mean about 1e-4, max 8.9e-4); bit-identical at the lengths tried up to 1024.
- One-row steps drift from the tool, on dense texts too (up to 23 of 257 best tokens missed); 8-row prompt steps over the 8192 window miss 6 of 33, 8-row decode steps none.
- Two lanes in one step: mean error 0.22, one other best token in 512 rows.
- `splash generate` on a first run: 781 prompt tokens at 315 tok/s, slower than the test's figures.
- The 6.4e-3 state error of one head of layer 0 (`tests/m6_gdn.rs`), within its bound.
- `blk.40` (the MTP block; its attention and MoE tensors are Q5_K) is not covered.

.:
- Branch: dev; `main` is fast-forwarded after each verified phase, nothing pushed
- Uncommitted: P5 slices 1-4 (draft weights, independent rows, draft ops and forward); P6 slices 1 and 2 wait on the branches `worktree-agent-a7137da47fe58d54f` and `worktree-agent-a23d8f5f1201a0ca9`

reference/ clones: untouched, clean.

## Next step

P5 (`.agents/plans/2026-12-19-rust-port/p5-draft.md`): check the whole draft on real weights (`tests/m6_draft.rs`), then the greedy cycle and `--draft` (slice 5), speed (6), sampling with the draft (7). Then merge P6's two branches and go on with `p6-server.md`.

## Autopilot (active)

The run `.agents/autopilot/2026-12-24-p4-to-p6/` goes on: read its `brief.md` and `log.md`. Not lifted: the ask rules (`mingo autopilot lift-rules` is the user's to run), so the push after each phase is parked. No local Qwen delegation in this run; LLMBar's model may be started and stopped for oracles, never beside our model.

## Open questions

- Settled 2026-12-24 by the user, for P5: our speculative output must equal our own greedy without draft; agreement with splash-m1 is measured and reported, not required. Care: our near ties flip with the step size, which speculative decoding varies (182 of 4972 rows of splash-m1's stream are not its own target's best token). Record it in the P5 plan's Decisions log.
- Not acted on: `mingo project setup --apply` (checkers for javascript, shell and swift, the dependency scanner).
- The rustfmt hook of the suite falsely used edition 2021; fixed in mingo-core 2.17.2, which a new session loads. Mingo07-dev/Mingo-Suite#53 (open): `mingo-llama stop` should say when LLMBar's model still runs. Check it with `mingo-llama status`.
