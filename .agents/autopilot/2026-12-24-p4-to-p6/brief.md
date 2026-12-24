# Autopilot brief — P4 to P6

Started 2026-12-24. Host: claude, permission mode: bypassPermissions.

## Goal

P4 then P5 then P6 of `.agents/plans/2026-12-19-rust-port/plan.md`, as far as the weekly budget (up to 100 %) goes.
- P4: slice 7 (sampler, Done when 5 of `p4-long-context.md`) and slice 8 (to 524,288 tokens, D5); `cargo test --workspace --release --no-fail-fast -- --include-ignored`, clippy and fmt clean.
- P5: DFlash2 draft + verify, verify-rows all; speculative output equal to our own greedy without draft (user decision); agreement with splash-m1 measured and reported; decode >= 100 tok/s.
- P6: OpenAI server (chat completions + streaming, tool calls), usable by LLMBar / `mingo llm` in place of splash-m1; tool-call tests pass.
- Each phase gets its plan in `.agents/plans/2026-12-19-rust-port/` before code.

## Limits and rules

Off limits: `reference/` (read only), `~/Library/Application Support/Splash*`, no models or personal paths committed. No deadline. Commit locally on dev per unit of work; after each verified phase fast-forward main and push dev and main.

## Tools

Claude subagents and sub-sessions: yes. Local Qwen (`llama` provider): NO for this run. LLMBar's model: may be started and stopped for splash-m1 oracles, never together with our model (about 27 GB); leave it off at the end. Browser: not needed.

## Decision policy

minor

## Permissions granted at intake

bypassPermissions; lift the 74 ask rules at resume (`mingo autopilot lift-rules`, user said yes); `request_keep_awake` at resume; no other folders or installs.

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
