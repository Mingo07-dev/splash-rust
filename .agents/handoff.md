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
- Single runs: prefill 709 / 681 / 618 / 578 tok/s at 4096 / 8192 / 32768 / 131072 (upstream's tool: 698 / 696 / 653 / 600); 30.4 GB allocated at 128K, no swap.
- The sparse selection ops (P4 slice 2) are checked on constructed inputs (`tests/selection.rs`, no model needed).
- Past 2051 tokens prompts and decode steps go through the sparse attention (P4 slices 3-4): all 257 rows of the 4096 and 8192 windows, decoded 8 rows a step, have upstream's best token.
- Free one-row greedy runs share 13 (4096) and 11 (8192) of 257 tokens with splash-m1's streams; why they part was not traced.
- A prompt step takes at most 2048 rows (`MAX_PROMPT_ROWS`): the kernels skip more without an error, so `Block::prompt` refuses it.
- `cargo test --workspace --release -- --include-ignored` last passed whole after P4 slice 4; after slice 5 only its two model tests, `mingo test`, clippy and fmt (add `--no-fail-fast`: a failure hides the binaries after it). clippy and fmt clean.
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

P4 (`.agents/plans/2026-12-19-rust-port/p4-long-context.md`, approved, D1-D4 in its Decisions log): slice 0 done (`c7bd54e`, long oracle in `testdata/oracle/long/`); slice 1 done (KV to a capacity, `splash generate --context`); slice 2 done (`indexer_project`, `indexer_select`, `attention_block_lists`); slices 3 and 4 done (sparse prefill and decode); slice 5 done (to 128K, needle). Next slice 6, prefill speed: measure 2K/8K/32K/128K on a quiet machine, the same lengths through splash-m1 cold, fix only what the profile names (Done when 3, D2). Scope goes to the native 1M in slice 8, D5 on memory still open.

## Open questions

- Before P5: what "token-identical to splash-m1" should mean. Its greedy output depends on its decode path with the draft: 182 of 4972 rows are not its own target's best token. Either match that path, numerics included, or require our speculative output to equal our own greedy. The second needs care too: our near ties flip with the step size, which speculative decoding varies.
- Not acted on: `mingo project setup --apply` (checkers for javascript, shell and swift, the dependency scanner).
- Not reported to Mingo-Suite: its rustfmt hook checks with edition 2021, the project is edition 2024, so it reports false differences. `cargo fmt --check` is the authority.
