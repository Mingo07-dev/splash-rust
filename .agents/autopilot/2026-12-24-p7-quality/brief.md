# Autopilot brief — p7-quality

Started 2026-12-24. Host: claude, permission mode: bypassPermissions.

## Goal

P7 of `.agents/plans/2026-12-19-rust-port/plan.md`: objective-1 acceptance, the quality harness (coding, maths, tool calls, refusals) on `splash serve` against splash-m1, results equal within noise. Done when:
- `m6_teacher`, `m6_needle` and `m6_prefill` are reported on the current `dev` (on AC power, nothing else on the GPU);
- the four areas are compared under a prompt set, settings and rule fixed in the P7 plan before any measure;
- regressions of ours beyond noise are fixed or explained; neither rule nor prompts are adjusted to pass;
- `report.md` says plainly which acceptance criteria of objective 1 are met. Speed is not one of them today (77.9 tok/s with the draft, splash-m1 83.6, goal 100): the bar is the user's open decision; no speed work in this run.

## Limits and rules

Off limits: `reference/` (read only), `~/Library/Application Support/Splash*`, `oxil-analysis.md` in the plan folder (another session writes it). No models, personal paths, secrets or `.agents/plans/` committed (public repository). No deadline; weekly budget up to 100 %. Commit locally on dev per unit of work; after each verified phase fast-forward main and push dev and main (no force). A push denied by the guard or an ask rule is parked, never reached another way.

## Tools

Claude subagents and sub-sessions: yes. Local Qwen (`llama` provider): NO for this run. LLMBar's model (splash-m1): may be started and stopped for the oracle, never in memory together with ours, off at the end; never print or store its `apiKey`, never change its settings. Browser: not needed. No installs, no other folders.

## Decision policy

minor

## Permissions granted at intake

bypassPermissions; `request_keep_awake` granted. The ask rules stay in force: the agent does not run `mingo autopilot lift-rules` nor loosen any rule.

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
