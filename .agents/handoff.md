# Handoff

- **Date:** 2026-12-23
- **Plan:** `.agents/plans/2026-12-19-rust-port/p3-qwen4-decode.md` (P3, local only)

## Goal

P3: the Qwen4 graph and greedy decode of M6 Cyber on the M1 Max GPU, checked against splash-m1 1.8.2-m1 through upstream's teacher-logits tool (decisions D1-D3 in the plan).

## State

- P3 step 0 (prerequisites) is done and committed (`d25face`).
  - `testdata/oracle/decode/streams.json` holds 20 temperature-0 streams from splash-m1, each repeated twice.
  - `testdata/oracle/decode/teacher/` holds 20 teacher-logits windows (4,972 rows: per row the forced id, its rank and the top-32 logits) and `summary.json`.
  - The plan's verify line passed: the counts are consistent with the streams.
- Finding, recorded in the P3 plan under "Oracle findings" and in `plan.md` Risks: splash-m1's temperature-0 streams are not its target's argmax.
  - 182 of 4,972 rows deviate (ranks 1-19, gaps up to 7.9 logits), all in prose.
  - A fresh-prefill probe of the server picks the tool's argmax at 89 of them, so the large gaps come from its decode path with the draft.
  - Teacher-logits stays the P3 oracle; Done when 4 is unchanged.
- LLMBar's model was started on demand by the probe's requests (through the proxy on 8080); LLMBar's idle stop (30 min) brings it down. Nothing else is running.
- Open TODO items: 2 (Remember: objective 2 quants, P10 kernels and sparsity).

.:
- Branch: dev
- Last commits:
  - d25face feat(oracle): decode oracles for P3 from splash-m1 and teacher-logits
  - e1d1e48 docs(todo): remember kernels and activation sparsity for P10
  - 414aefd docs(agents): roadmap adds Muse Glimmer 1.5, optimisation and coverage
  - 8bc2bbd docs(agents): handoff before P3 step 0
  - 99fa95a docs(agents): allow building the teacher-logits oracle tool
- Uncommitted: none

reference/incoai-splash-1.8.2:
- Branch: (detached)
- Last commits:
  - dc47951 Add the 1.8.2 release notes and name oQh in the README
- Uncommitted: none

reference/paperniuk-splash-1.8.2-m1:
- Branch: (detached)
- Last commits:
  - 9fbac1e test: skip chained-stress on Apple7/8, whose MMA expert passes never chain
- Uncommitted: none

## Next step

P3 S1 (weights and op kernels): `qwen4/dimensions.rs` and `weights.rs` per upstream's tensor plan (`R/model/GgufImage.cpp:662-900`), op tests on real M6 rows (plan step 1). Read `research-p3-decode.md` first.

## Open questions

- Before P5: what "token-identical to splash-m1" should mean, given that splash-m1's own greedy output depends on its decode path with the draft. One option is to match that path numerics included. The other is to require our speculative output to equal our target-only greedy and compare with splash-m1 up to its deviations. The question is in the P3 plan's "Oracle findings".
- Still from the previous handoff, not acted on: `mingo project setup --apply` (checkers for javascript, shell and swift, the dependency scanner).

## Files touched

.:
- .agents/handoff.md: this handoff.
- .agents/mingodev.json: `appsecExternalLlm: "code"` (user's yes this session).
- .gitignore: `__pycache__/`.
- AGENTS.md: a "Decode oracle (P3)" command row, and the status line (P3 step 0 done, S1 next).
- scripts/oracle/build-teacher-logits.sh: builds `build/engine-tests/teacher-logits` in the pinned paperniuk clone (about 1 min 40 s).
- scripts/oracle/decode_prompts.json: the 20 decode prompts (12 chats, 8 texts).
- scripts/oracle/dump_decode.py: temperature-0 streams through LLMBar into `streams.json`.
- scripts/oracle/dump_teacher_logits.py: teacher-logits over each stream into `teacher/`, with LLMBar's model down.

reference/incoai-splash-1.8.2:
- untouched.

reference/paperniuk-splash-1.8.2-m1:
- `build/` only (gitignored there): teacher-logits, `libsplash.a` and `splash.metallib` from the build script; the clone itself is clean.
