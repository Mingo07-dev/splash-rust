# Handoff

- **Date:** 2026-12-28 (Next, repositories); the rest 2026-12-25
- **Plan:** `.agents/plans/2026-12-19-rust-port/plan.md` (phases; local only), with one file a phase beside it.

## Next

**Autopilot run `p9-glimmer`, paused on 2026-12-28 at about 00:30 because the computer was switched off.** The user says "riprendiamo l'autopilot p9-glimmer" to go on: `mingo autopilot resume`, then read `.agents/autopilot/2026-12-27-p9-glimmer/brief.md` (limits, permissions, nothing to be asked again), its `log.md` and `.agents/plans/2026-12-19-rust-port/p9-glimmer.md`. The user is away during the run: park questions in `log.md`.

Slices 1 to 5 are done and committed on `dev` (not pushed): Muse Glimmer runs with its draft through `splash generate`. Next is slice 6, in the order written there:

1. Memory at 128K with the draft: about 21.4 GB computed, the limit is 20. Prompts to the draft in smaller parts, fewer prefix copies (`MOST` in `crates/splash-engine/src/prefix.rs`), then `glimmer_needle` and `glimmer_resume` with the draft.
2. Done on 2026-12-28: splash-m1 1.9.1 timed with a free GPU, **the bar of check 3 is 24.5 tok/s** (ours 23.2), 25.9 at 4K and 8K (ours 27.7 and 21.2). Its cycle is as long as ours (148.6 ms against 147.5); it keeps more tokens of each (3.65 against 3.44), as it tries trees of 8 rows and we only chains.
3. Experiment A of `p9-speed-notes.md`: a wide tile for uniform Q4 blocks (A0 says at least 12 ms less of a 147 ms cycle).
4. Spares beside the chain (+3 to +6 % simulated): what the whole gap to splash-m1 comes from. Step 3 or this one alone should pass the bar narrowly, both by about 10 %.

Then slice 7 (server: `p9-server-notes.md`) and slice 8 (images: `p9-vision.md`, with a focused security review of the image parsers), `report.md`, `mingo autopilot stop`, commit of the run files.

Checks of the plan: 1 (upstream's best tokens), 2 (same tokens with the draft) met; 4 (needles, memory) met without the draft; 5 (M6 unchanged) holds so far; 3 (speed) and 6 (images) open.

To know: this Mac has 24 GPU cores; one model in memory at a time; the GPU slows by about 12 % after 15-20 s of load; the tests' environment variables are in `AGENTS.md`, the paths of the models in `~/models/glimmer/` and `~/models/qwen4-m6/`, splash-m1 1.9.1 in `~/models/engines/splash-m1-1.9.1-m1.1`. The run's scratchpad was under `/private/tmp` and may be gone.

## Goal

Objective 1 is met but for the 100 tok/s: decode is above splash-m1 (91.7 against 83.6 on the 20 oracle texts) since 2026-12-25. Missing for 100: about 3 ms of a 37.8 ms cycle, or 3.78 tokens a step instead of 3.49. Every lever of `.agents/plans/2026-12-25-cycle-cost/plan.md` is measured (its "Results"); what is left there is better chances of the guesses, not a cheaper rule.

The MTP head as the draft in long contexts was measured offline and dropped at its gate: +2.6 % simulated, +10 % asked (`.agents/plans/2026-12-25-long-draft/plan.md`, "Results"). The dearer cycles of long contexts were then taken apart (same plan, "Cycle in long contexts"): on the one long text timed with a free GPU they cost about 3.3 ms more than on a short one, spread over many kernels (sparse row attention 1.5, MoE 0.7, five others 0.1-0.4 each), and the attention kernel is within about 0.5 ms of its floor. So the simulated 98 tok/s is not in reach by this way. Done from it: a draft head for Latin scripts, +2-3 % on Italian text. The draft head in 4 bits was measured and dropped: +1.3 % on the 20 texts, -0.4 % on real use, +1 % asked on both (same plan). No measured speed lever is left, and the prompt logits that move with the prefill's chunk size are explained (State).

## State

- P7 is finished: coding, maths, tool calls, refusals and Italian equal within noise of splash-m1 on 720 answers a server, the 20 judged briefs too (`p7-quality.md`, `.agents/autopilot/2026-12-24-p7-quality/report.md`). The harness is `scripts/oracle/quality/`; its answers stay in `testdata/oracle/quality/`, so a rerun of ours alone compares with splash-m1's kept ones.
- P3 to P6 are finished, but for P5's speed: 91.7 tok/s mean greedy on the 20 oracle prompts, 56.0 at 4K, 46.3 at 8K, 82.0 sampled (41.9 without the draft; splash-m1 83.6, 54.6 and 44.7, goal 100). On 12 prompts like real use (4K-16K, `m6_use`): 87.6 mean against splash-m1's 86.2, a tie.
- Speed levers done on 2026-12-25: the draft's head over part of the vocabulary (small, Latin, Chinese or whole), the exact tree of guesses, then cheaper cycles: a wide tile for the long projections, fused hyper-connections, MoE rows read in place and one pass for its route, the GDN spine in 16 SIMD groups, the GPU started on the first two layers while the host puts the rest together (`FIRST_LAYERS`).
- `CYCLE_COSTS` are medians of whole cycles (27.4 ms for 1 row, 41.3 for 8). They must follow when a step's cost changes, and with them the chances in the tests of `speculation.rs`.
- Exact mode (`RowMode::Independent`) is the default of `generate` and `serve`: a row's bits do not depend on its step's other rows (`m6_rows`). The oracle tests keep `RowMode::Shared`, equal to upstream.
- `splash serve` answers one request at a time and goes on from the last prompt's states. LLMBar has not started it yet: its settings are the user's.
- The whole suite with the ignored tests takes about 95 min; the long ones are `m6_teacher` (31 min), `m6_needle` (29) and `m6_prefill` (10). `Model::load` takes about 27 GB: one model at a time, LLMBar's included.
- Prompt logits move with the prefill's chunk size because a sum over a projection's inputs is split in a number of parts that depends on the step's rows: in the prefill projections (`selection.rs`, `linear_tile`) and, below 136 rows, in the attention (`ops/attention.rs`, `sequence_splits`). With both fixed, chunks of 1000, 100 and 80 rows give the logits of one whole chunk, bit for bit (2000 tokens). It is rounding: one bf16 ulp in one value a row of the embeddings moves the logits as much (1.03 against 0.9-1.8, 2048 tokens). Left as it is: fixing the projections' splits alone costs 17 % of the GPU time at 40 rows, 7 % at 128, 0.4 % at 1024, and at 2048 rows the logits already equal upstream's.

Not investigated:

- A residual against the tool above 1024 prompt rows (mean about 1e-4, max 8.9e-4); bit-identical at the lengths tried up to 1024.
- One-row steps drift from the tool, on dense texts too; two lanes in one step have a mean error of 0.22.
- The 6.4e-3 state error of one head of layer 0 (`tests/m6_gdn.rs`), within its bound.
- Which operation makes a prefill step of up to 64 rows differ from the same rows in a larger one (up to 2.5 on a logit), once the splits above are fixed.
- Why splash-m1's server parts from upstream's own tool on 4 of 9 long texts.

`blk.40` (the MTP block) is not loaded; it holds Qwen's current weights within Q5_K rounding.

.:
- Branch: `dev` is ahead of `main` by P9's slices 1 to 5; both are ahead of GitHub (400cacc): pushing is left to the user. `main` waits for the run's end.
- Uncommitted: the run folders `2026-12-27-nemochonk-choice` (finished) and `2026-12-27-p9-glimmer` (paused) in `.agents/autopilot/`
- Left over: branches `p9-slice3a`, `p9-slice3b`, `p9-slice5a` (all on `dev`) and their worktrees in the run's scratchpad; removing them waits for the user's yes.

reference/ clones: untouched, clean.
