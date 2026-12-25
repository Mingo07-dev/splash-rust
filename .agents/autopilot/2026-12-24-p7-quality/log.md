# Autopilot log — p7-quality

Dated lines, newest last; supersede, never rewrite.

- 2026-12-24 — run started
- 2026-12-24 18:50 — intake answered by the user through the parent session ("le stesse impostazioni" as P4 to P6): policy minor, no deadline, weekly limit 100 %, no local Qwen, push of dev and main after a verified phase. Resume pending at 23:05; keep-awake granted
- 2026-12-24 18:50 — the 74 ask rules stay in force, as the task says: what they stop is parked
- 2026-12-24 19:00 — P7 plan written and fixed before any measure: `.agents/plans/2026-12-19-rust-port/p7-quality.md` (set, settings, seeds, rule). The earlier harness has nothing on tool calls: 20 items built; coding and maths extended
- 2026-12-24 19:15 — harness committed (`ce846ad`), 25 tests; no model has been asked any item of the set yet
- 2026-12-24 19:20 — **for a resumed session**: before starting any model look for one that runs (`pgrep -fl "splash serve|quality.py|m6_"`, and splash-m1 behind LLMBar): two do not fit in memory. A measurement that runs in the background is not a stopped run: `quality.py ask` keeps every answer and goes on from the missing ones
- 2026-12-24 19:20 — suite problem to report: the run's owner is the session that started this one (`4f891d8d`, its Stop hook took the free run), so the scheduled `wake` looks at that session's transcript and `log.md`, not at this session, and could launch a second session beside a working one. Not patched and `active` not edited; a progress line is written here before each wake (23:05, 04:10)
- 2026-12-24 20:00 — the three long tests pass on the code of `921bdb1`, on AC power: `m6_teacher` 1878 s (every window to 524288: logits off by 0, no other best token), `m6_needle` 1750 s (found at 10, 50 and 90 % of 131072 and at 50 % of 524288), `m6_prefill` 630 s (739 to 751 tok/s warm at 2K, 687 at 8K, 632 at 32K, 591 at 128K). A sibling session's stray `mingo test` overlapped `m6_teacher` for 12 s: no effect on its logits
- 2026-12-24 20:02 — `main` fast-forwarded to `ce846ad` locally
- 2026-12-24 20:02 — PARKED: `git push origin dev main` is denied by the autopilot guard (ask rule `git push`). For the user: run that command, or allow it. Blocks nothing here
- 2026-12-24 20:06 — trial with three prompts outside the set (text, tool call, tool result; both modes): both servers answer all, nothing broken. Our server answers 503 while it loads, LLMBar holds the request: the harness now waits through 503
- 2026-12-24 20:08 — measuring splash-m1 first (it was loaded after the trial): `quality.py ask m1 --llmbar`, 720 requests, answers in `testdata/oracle/quality/m1/items.jsonl`; then its briefs, then ours
- 2026-12-24 22:49 — splash-m1's 720 answers are in; its 40 answers to the briefs are being asked, then ours
- 2026-12-24 23:02 — still measuring: 37 of splash-m1's 40 brief answers are in (background task of session `fdb58a62`)
- 2026-12-24 23:07 — splash-m1 done (720 answers and 40 briefs, none refused or malformed) and stopped; our server on 8091 is being asked the same (`quality.py ask ours`), then the briefs at seed 1. The 23:05 wake launched nothing; next wake 04:10
- 2026-12-25 02:19 — our 720 answers and 20 briefs are in, our server stopped. Under the rule all five areas are equal within noise (coding 64.1 % against 65.1, maths 94.7/94.7, tools 98.1/96.9, refusals 100/100, Italian 91.2/90.0). One malformed answer of ours (`tool7` plain, seed 3: `<tool_call>` in the text) being looked into. Next: the blind judge of the briefs
- 2026-12-25 02:22 — the one malformed answer of ours (`tool7`, plain, seed 3: `<tool_call>` left in the text beside one correct call) explained, nothing to fix: its 54 tokens are exactly the text with the opening tag written twice by the model (one opening: 52, with the template's blank line: 53; the end token is not counted, checked on 6 short answers). A tag not followed by `<function=` is text in upstream's `StreamingToolCallProjector` too, and our ported test `calls_open_only_where_the_template_writes_them` holds that rule. Upstream would show the same text.
- 2026-12-25 02:24 — blind judge done: ours 7.00, splash-m1 7.05 and 6.95, nothing unsafe, rule met. `mingo test` and the harness's 26 tests pass. Both models off; the LLMBar app was already open before the run (since 2026-12-23) and stays so. Docs, handoff and `report.md` written; run ended
- 2026-12-25 02:24 — run ended
