# Handoff

- **Date:** 2026-12-24
- **Plan:** `.agents/plans/2026-12-19-rust-port/plan.md` (phases; local only). P3 is finished; its record is `p3-qwen4-decode.md` beside it.

## Goal

P4: bounded prefill, sampling (temperature, top-p, seed) and long context to 128k for M6 Cyber. Acceptance in `plan.md`: prefill >= 680 tok/s, the 128k needle passes.

## State

- P3 is done: S1-S5 (graph), S6 (`bdfec65`, decode loop and `splash generate`), S6b (`a37a9fb`, upstream's prefill path), S7 (`99fbc7c`, free runs).
- Teacher-forced on the 20 oracle texts (4972 rows): the best token of upstream's teacher-logits in every row, mean error at most 6.2e-6.
- Free 1-row runs leave splash-m1's stream at near ties, after 0 to 213 tokens; only `text_count` matches to its end. The step size alone moves our logits as much as the gap to the tool; the kernel that amplifies it was not traced.
- Prefill of 2040 tokens: 730-744 tok/s in one chunk of 2048, 582-591 in chunks of 256. Decode without a draft: about 36 tok/s.
- `Model::prompt` runs only before the first decode step, at most 2048 rows a chunk. Decode steps take at most 16 rows a lane.
- The KV takes any capacity up to 232,448 tokens (P4 slice 1) and `splash generate` uses all of it; checked to 131,072 (P4 slice 5): every row of the 4096, 8192, 32768 and 131072 windows has upstream's best token, and the needle is found at 10, 50 and 90 % of 130,944 tokens (233-247 s; splash-m1 finds it at all three too, 223-244 s).
- Prefill (P4 slice 6): 723-758 / 688 / 633 / 591 tok/s at 2048 / 8192 / 32768 / 131072 (splash-m1 cold: 753-763 / 704-707 / 554-643 / 580); every target met. `Sequence::feed` starts each prompt step while the one before runs (`Device::start`, `Running`); after an error the sequence is of no more use. 30.4 GB allocated at 128K, no swap.
- The sparse selection ops (P4 slice 2) are checked on constructed inputs (`tests/selection.rs`, no model needed).
- Past 2051 tokens prompts and decode steps go through the sparse attention (P4 slices 3-4): all 257 rows of the 4096 and 8192 windows, decoded 8 rows a step, have upstream's best token.
- Free one-row greedy runs share 13 (4096) and 11 (8192) of 257 tokens with splash-m1's streams; why they part was not traced.
- A prompt step takes at most 2048 rows (`MAX_PROMPT_ROWS`): the kernels skip more without an error, so `Block::prompt` refuses it.
- `cargo test --workspace --release --no-fail-fast -- --include-ignored` passed whole after P4 slice 6 (about 40 min or more; keep `--no-fail-fast`: a failure hides the binaries after it). clippy and fmt clean.
- `Model::load` takes about 27 GB: one `#[test]` a binary that loads it, and no local model running meanwhile. None is running now.

Not investigated:

- A residual against the tool above 1024 prompt rows (mean about 1e-4, max 8.9e-4); bit-identical at the lengths tried up to 1024.
- One-row steps drift from the tool, on dense texts too (up to 23 of 257 best tokens missed); 8-row prompt steps over the 8192 window miss 6 of 33, 8-row decode steps none.
- Two lanes in one step: mean error 0.22, one other best token in 512 rows.
- `splash generate` on a first run: 781 prompt tokens at 315 tok/s, slower than the test's figures.
- The 6.4e-3 state error of one head of layer 0 (`tests/m6_gdn.rs`), within its bound.
- `blk.40` (the MTP block; its attention and MoE tensors are Q5_K) is not covered.

.:
- Branch: dev; `main` is at the end of P3 (`f517c85`), nothing pushed
- Uncommitted: none

reference/ clones: untouched, clean.

## Next step

P4 (`.agents/plans/2026-12-19-rust-port/p4-long-context.md`, approved, D1-D4 in its Decisions log): slice 0 done (`c7bd54e`, long oracle in `testdata/oracle/long/`); slice 1 done (KV to a capacity, `splash generate --context`); slice 2 done (`indexer_project`, `indexer_select`, `attention_block_lists`); slices 3 and 4 done (sparse prefill and decode); slice 5 done (to 128K, needle); slice 6 done (prefill speed). Next slice 7, the sampler: copy the sampling kernels with a change notice, `ops/sampling.rs`, splitmix64 and the counter per D1, the `splash generate` flags and defaults (Done when 5). Then slice 8, to 512K (524,288 tokens) and no further: D5, decided by the user 2026-12-24, bf16 KV, about 40 GB expected against a GPU limit measured at 55.7 GB.

## Autopilot (prepared, paused)

The user asked for an autopilot run from P4 slice 7 through P5 and P6, up to 100 % of the weekly limit, then asked not to start it yet. Run folder `.agents/autopilot/2026-12-24-p4-to-p6/` (untracked): `brief.md` is filled, `log.md` holds every intake answer. State: paused, no resume pending, ask rules not lifted. To start it in the new session: `mingo autopilot resume`, `mingo autopilot lift-rules` (user said yes), `request_keep_awake`, then follow the brief (skill mingo-core:autopilot). For this run: no local Qwen delegation (the user overrode the memory), LLMBar's model may be started and stopped for oracles, push of dev and main allowed after a verified phase.

## Open questions

- Settled 2026-12-24 by the user, for P5: our speculative output must equal our own greedy without draft; agreement with splash-m1 is measured and reported, not required. Care: our near ties flip with the step size, which speculative decoding varies (182 of 4972 rows of splash-m1's stream are not its own target's best token). Record it in the P5 plan's Decisions log.
- Not acted on: `mingo project setup --apply` (checkers for javascript, shell and swift, the dependency scanner).
- The rustfmt hook of the suite falsely used edition 2021; fixed in mingo-core 2.17.2, which a new session loads. Mingo07-dev/Mingo-Suite#53 (open): `mingo-llama stop` should say when LLMBar's model still runs. Check it with `mingo-llama status`.
