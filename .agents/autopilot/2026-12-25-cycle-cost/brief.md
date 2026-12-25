# Autopilot brief — cycle-cost

Started 2026-12-25. Host: claude, permission mode: auto.

## Goal

Beat splash-m1's decode speed (83.6 tok/s mean on the 20 oracle texts; ours 80.6) and go on towards 100, by making a decode cycle cheaper (about 43 ms for 3.46 tokens: 83.6 needs under 41, 100 under 35). The bar is not lowered. Read `.agents/handoff.md`, `.agents/plans/2026-12-25-cycle-cost/plan.md`, `.agents/plans/2026-12-25-exact-tree/plan.md`. Done when:
- `m6_needle` passes (first step; if it fails, fix that before anything else);
- `m6_speculate` is above 83.6 on the 20 texts, or every lever has been measured and the report says what each gave and what is missing for 100;
- exact mode holds: greedy tokens with the draft = without, `m6_rows` passes. A fast mode without it is the user's decision: park;
- after the last code edit: `mingo test`, clippy, fmt, m6_rows, m6_speculate, m6_teacher and the m6 tests of what changed; AGENTS.md, handoff and plan current.
One lever at a time: measure, keep only if it gains, commit. When a step's cost changes, update CYCLE_COSTS and the chances in the tests of speculation.rs.

## Limits and rules

Off limits: `reference/` (read only), `~/Library/Application Support/Splash*`. No deadline; weekly limit up to 100 %. Commit locally on dev per unit of work; fast-forward main locally after a verified phase. No push. No installs. Public repository: no models, personal paths, secrets or `.agents/plans/` committed.

## Tools

Claude subagents and sub-sessions: yes, but never two GPU jobs at once. Local Qwen: no (it takes the GPU). LLMBar's splash-m1 may be started for the oracle, never in memory with our model, off at the end; never print its apiKey nor change its settings.

## Decision policy

minor

## Permissions granted at intake

Keep-awake granted (session_idle). The ask rules stay in force: never run `mingo autopilot lift-rules`; park what they stop.

## Run rules

- The user is away: never stop to ask. A step that needs the user's choice or an action only the user can take is
  parked in log.md (dated: the question, the options, what it blocks); go on with what can be done now.
- Stand in for the user where you can (live tests, new sessions, installs and restarts granted above); park only
  what truly needs the user. Context large: handoff, then a successor session pointed at this brief.
- Never `rm -r` a variable or glob path (it prompts the user and a guard denies it): use `mktemp -d` or a literal
  path; give every subagent and sub-session brief this line.
- Decisions per the policy above. Never take outward or irreversible actions not granted above (push, publish,
  send, delete, spend).
- Usage limit reached: nothing to do. The resume in the OS scheduler continues the run after the 5-hour window
  resets (`mingo autopilot status`).
- The suite's rules still apply: checks, tests, review, commit per unit of work.
- At the end: report.md (template in the autopilot skill), `mingo autopilot stop` (it removes the pending resume),
  then commit the run files when the commit mode allows.
