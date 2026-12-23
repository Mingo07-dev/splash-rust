# Handoff

- **Date:** 2026-12-23
- **Plan:** `.agents/plans/2026-12-19-rust-port/plan.md` (phases; local only). P3 is finished; its record is `p3-qwen4-decode.md` beside it.

## Goal

P4: bounded prefill, sampling (temperature, top-p, seed) and long context to 128k for M6 Cyber. Acceptance in `plan.md`: prefill >= 680 tok/s, the 128k needle passes.

## State

- P3 is done: S1-S5 (graph), S6 (`bdfec65`, decode loop and `splash generate`), S6b (`a37a9fb`, upstream's prefill path), S7 (`99fbc7c`, free runs).
- Teacher-forced on the 20 oracle texts (4972 rows): the best token of upstream's teacher-logits in every row, mean error at most 6.2e-6.
- Free 1-row runs leave splash-m1's stream at near ties, after 0 to 213 tokens; only `text_count` matches to its end. The step size alone moves our logits as much as the gap to the tool; the kernel that amplifies it was not traced.
- Prefill of 2040 tokens: 730-744 tok/s in one chunk of 2048, 582-591 in chunks of 256. Decode without a draft: about 36 tok/s.
- `Model::prompt` runs only before the first decode step, at most 2048 rows a chunk. Decode steps take at most 16 rows a lane.
- The KV takes any capacity up to 232,448 tokens (P4 slice 1), but attention is dense only, so prompt and answer together stay within 2051 tokens.
- The sparse selection ops (P4 slice 2) are checked on constructed inputs (`tests/selection.rs`, no model needed); the graph does not call them yet.
- `cargo test --workspace --release -- --include-ignored` passed after P4 slice 2. clippy and fmt clean.
- `Model::load` takes about 27 GB: one `#[test]` a binary that loads it, and no local model running meanwhile. None is running now.

Not investigated:

- A residual against the tool above 1024 prompt rows (mean about 1e-4, max 8.9e-4); bit-identical at the lengths tried up to 1024.
- Two lanes in one step: mean error 0.22, one other best token in 512 rows.
- `splash generate` on a first run: 781 prompt tokens at 315 tok/s, slower than the test's figures.
- The 6.4e-3 state error of one head of layer 0 (`tests/m6_gdn.rs`), within its bound.
- `blk.40` (the MTP block; its attention and MoE tensors are Q5_K) is not covered.

.:
- Branch: dev; `main` is at the end of P3 (`f517c85`), nothing pushed
- Uncommitted: none

reference/ clones: untouched, clean.

## Next step

P4 (`.agents/plans/2026-12-19-rust-port/p4-long-context.md`, approved, D1-D4 in its Decisions log): slice 0 done (`c7bd54e`, long oracle in `testdata/oracle/long/`); slice 1 done (KV to a capacity, `splash generate --context`); slice 2 done (`indexer_project`, `indexer_select`, `attention_block_lists`); next slice 3, prefill through the sparse path (`addPrefillQsa`): project, `indexer_prompt`, select, lists, then the sparse split and reduce kernels; read `research-p4-long-context.md` and slices 2-3 of the plan first. Scope goes to the native 1M in slice 8, D5 on memory still open.

## Open questions

- Before P5: what "token-identical to splash-m1" should mean. Its greedy output depends on its decode path with the draft: 182 of 4972 rows are not its own target's best token. Either match that path, numerics included, or require our speculative output to equal our own greedy. The second needs care too: our near ties flip with the step size, which speculative decoding varies.
- Not acted on: `mingo project setup --apply` (checkers for javascript, shell and swift, the dependency scanner).
- Not reported to Mingo-Suite: its rustfmt hook checks with edition 2021, the project is edition 2024, so it reports false differences. `cargo fmt --check` is the authority.
