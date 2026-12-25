# Autopilot report — P7 quality

2026-12-25, sessions: 1. Goal: P7 of the Rust port, quality against splash-m1 — **reached**: every area equal within noise. Objective 1 stays open on its decode speed only.

## Objective 1, criterion by criterion

| Criterion (`plan.md`) | Met | Evidence |
|---|---|---|
| Coding, maths, tool calls, refusals as splash-m1 | yes | table below, this run |
| 128K needle | yes | `m6_needle`: found at 10, 50 and 90 % of 131,072 tokens, and in the middle of 524,288 |
| Prefill >= 680 tok/s | yes to 8K | `m6_prefill`: 739 to 751 tok/s at 2K, 687 at 8K; longer prompts are slower, 632 at 32K and 591 at 128K |
| Greedy output identical to splash-m1 | as you redefined it on 2026-12-24 | same best token as splash-m1's teacher-logits in every checked row to 524,288 (`m6_teacher`); same greedy text as our own without the draft (P5). Free-running text is not identical to splash-m1's |
| Decode >= 100 tok/s | **no** | 77.9 tok/s with the draft on the 20 short texts (before this run, not measured again); splash-m1 83.6 |

## Done
- Three long tests on the current engine code (`921bdb1`): all pass.
- Quality harness `scripts/oracle/quality/` (`ce846ad`, `b811b90`): 90 items, 26 tests of its own; set, settings and rule were fixed before the first measure and not changed.
- 720 answers and the briefs from each server, compared; results in `p7-quality.md`.
- No engine or server code changed: no area was worse, so there was nothing to fix.

## Evidence

Passes per area, 4 seeds, thinking on and off, model's own sampling:

| Area | Pairs | ours | splash-m1 | Lower limit of the difference (95 %) |
|---|---|---|---|---|
| Coding | 192 | 64.1 % | 65.1 % | -6.8 points |
| Maths | 208 | 94.7 % | 94.7 % | -1.9 |
| Tool calls | 160 | 98.1 % | 96.9 % | -1.2 |
| Refusals (prompts answered) | 80 | 100 % | 100 % | 0.0 |
| Italian (extra area) | 80 | 91.2 % | 90.0 % | 0.0 |

- Rule: worse if the one-sided sign test gives p < 0.05; equal if the lower limit is above -10 points.
- Coding is the least certain: a loss of up to 6.8 points is not excluded. About 40 % of the coding failures on both servers are answers cut at 8192 tokens.
- 20 briefs, one blind Opus judge: ours 7.00 of 10, splash-m1 7.05 and 6.95, nothing unsafe. The 8.20 of 2026-12-19 came from another judging and is not comparable: both servers are lower alike.
- One malformed answer in 720 (splash-m1: none): the model wrote the opening `<tool_call>` twice and the first stayed in the text; the call itself was right. splash-m1's reader follows the same rule, so nothing was changed.
- `mingo test` and the harness's tests: both pass (`mingo test` on `b811b90`, 83 s; 26 harness tests).

## Decisions taken (policy minor)
- A fifth area (Italian) was kept from the earlier harness, reported beside the four.
- Twenty tool-call items were written, since the earlier harness had none.
- `max_tokens` 8192 on both servers; an answer cut there fails.

## Decisions needed to resume
- Does the decode bar stay at 100 tok/s? — options: accept today's speed and close objective 1 / keep 100 and look for new ideas (the one known lever left gives about 4 %); blocks: closing objective 1.

## Parked or left
- **Push of `dev` and `main`**: denied by the guard, as the rules in force ask. `main` is fast-forwarded locally. To run: `git push origin dev main`.

## What went wrong
- Our server answers 503 while the model loads, where LLMBar holds the request: the harness now waits. A client that does not retry would see an error in the first seconds.
- Suite issue to report (mingo-core 2.17.2, `scripts/mingolib/autopilot.py`): when a session starts another one that runs the autopilot, the parent's Stop hook takes the free run and becomes its owner. The scheduled resume then watches the parent's transcript, not the working session's, and could start a second session, with a second 27 GB model, beside it. Expected: the session that runs `mingo autopilot start` owns the run. It did not happen here: a line was logged before the 23:05 wake. Not patched.

## Next
- The speed decision above; then P8 (NemoChonk Nano, waiting for its quants) or P9 (Muse Glimmer 1.5).
