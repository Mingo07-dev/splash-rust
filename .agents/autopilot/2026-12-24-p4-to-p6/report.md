# Autopilot report — P4 to P6

2026-12-24, sessions: 1. Goal: P4, P5 and P6 of the Rust port — **partly reached**: P4 and P6 are done, P5 works but decodes at 75 tok/s instead of 100.

## Done
- **P4, long context** (`eb2de78` to `e987572`): sampler on the GPU, contexts to 524,288 tokens.
- **P5, DFlash2 draft** (`a245a47` to `49513d3`): greedy and sampled decoding with the draft (`--draft`), exact mode by default.
- **P6, OpenAI server** (`964f5ae` to `0b01e02`): `splash serve`, chat and text completions, whole and streamed, tool calls, prompt reuse, warm-up before "Ready".
- `scripts/oracle/time_decode.py` (`7b4e371`): decode speed of splash-m1 or of our server.

## Evidence
- Whole suite, ignored tests included, on commit `b430d97`: 40 of 40 test executables pass. After it only the `cache_salt` fix changed the code: `mingo test` and `m6_serve` on the real model pass, clippy and fmt clean. The other whole-model tests were not run again after that fix.
- P4: upstream's best token in every checked row of the windows to 524288; a needle found in the middle of 524,160 tokens.
- P5: greedy tokens with the draft equal those without on the 20 oracle texts and at 4K and 8K (257 tokens each).
- P5 speed, mean of the 20 oracle prompts:

| | tok/s |
|---|---|
| without the draft | 35.3 |
| with the draft, greedy | 74.4 and 75.1 (two runs) |
| with the draft, sampled | 69.2 and 70.1 (two runs) |
| through `splash serve`, greedy | 76.4 |
| splash-m1 | 83.6 |
| goal | 100 |

- P5 agreement with splash-m1 (reported, not required): seeded texts equal in 4 of 40; ours repeats itself 40 of 40, splash-m1 30 of 40.
- P6: mingo's own client gets its answers; LLMBar's own `LogParser` reads our log. Security review of the server: one low gap (`cache_salt` accepted but ignored), fixed.

## Decisions taken (policy minor)
- Exact mode is the default, over upstream's faster tiles, because the draft must not change the text. Plain greedy text may differ from before at near ties.
- Chains of proposals only, cut where they stop paying; no tree and no prompt lookup, which gained 0 to 2 % in simulation.
- The serial encoder stays: a concurrent one gained nothing measurable.
- `splash generate` samples by the model's defaults; greedy needs `--temperature 0`.
- The needle at 512K is tried at one depth only, and splash-m1 is not asked it.
- Server: 400 for what it cannot honour (`required` or named `tool_choice`, strict tools, JSON `response_format`, `ignore_eos`); 131,072 tokens by default; a public `--host` without a key is allowed with a warning, as upstream does.
- Prompt reuse keeps one sequence's states only, 8 copies at most, none on disk, and forgets them when `cache_salt` changes.

## Decisions needed to resume
- Is about 85-90 tok/s enough for P5, or is 100 still the bar? — options: accept what the known levers give / look for new ideas / allow a faster mode that is not exact (it saves about 1 ms a step on short prompts, so it would not reach 100 either); blocks: closing P5's speed.
- Same text for the same seed with and without the draft? — options: leave as is / couple the draws, for perhaps 5-8 % fewer tokens a cycle; blocks: nothing.

## Parked or left
- **Push of `dev` and `main`**: a permission rule asks for it and I do not lift my own rules. Everything is committed locally.
- **LLMBar started with our binary**: its settings are yours. Set `splashServer` to the absolute path of `target/release/splash` (the binary itself, no wrapper script) and start the model.
- `~/.local/bin/copilot-qwen` asks for the model `qwen4`; our server answers 404, it needs `qwen4-m6`.
- A one-row attention tile, for contexts past 2K tokens: designed in `p5-draft.md`, not written. Expected 7.5-10 ms less a cycle at 6000 tokens, nothing on the 20 short prompts.
- Narrower tiles for the other projections: about 4 %.

## What went wrong
- One subagent stopped on a permission prompt and was replaced.
- Two whole-model tests failed at first for mistakes in the tests themselves (`m6_restart`, `m6_serve`).
- Suite issues to report: mingo-core's checker runs `rustfmt` with edition 2021 on a 2024 project; its Stop hook asked for a second `mingo test` with no file changed, probably because the first ran under `taskpolicy` (not verified).

## Next
- P7 of `plan.md`: quality of the answers (coding, maths, tool calls, refusals) against splash-m1, which closes objective 1. Or the speed levers above first.
