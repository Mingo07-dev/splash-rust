# Autopilot brief — p9-glimmer

Started 2026-12-27. Host: claude, permission mode: auto.

## Goal

`.agents/plans/2026-12-19-rust-port/p9-glimmer.md`, slices 1 to 8 in order (user, 2026-12-27: "passaggi da 1 a 5 e poi continua", then "tutto, immagini comprese").
Reached when its six "Done when" checks pass, each with its evidence in the plan, and `report.md` exists.
Slice 8 (images) gets a detailed plan first (`p9-vision.md` beside it) and is then built without waiting for an approval.

## Limits and rules

- Commits: local on `dev`, one per finished and checked unit, no push. `main` untouched. The plans folder stays uncommitted (public repository).
- Order: slices 1 to 5 first. A slice whose check fails is debugged, not skipped; the speed bar (above splash-m1) is never lowered.
- M6 unchanged: its oracle tests and speeds as before, checked after every step that touches its code.
- One model in memory at a time; stop every server this run started; at least 16 GiB left free. Speeds only with nothing else on the GPU.
- LLMBar, `/opt/homebrew/bin/splash-m1` and `iogpu.wired_limit_mb` untouched. `reference/` read only, except the `teacher-logits` oracle tool through its script.
- No new crate, install or other download without the user: park it. No deletion outside what this run created.
- Weekly Claude usage: up to 100 % (the user, 2026-12-29; it was 85 %); handoff from 95 %.

## Tools

Claude subagents and successor sessions: yes. Local Qwen: no (not chosen at intake; it would also fight Glimmer for memory). No external LLM. Web: read only, for documentation.

## Decision policy

minor: decisions that change neither the project nor the goal (names, code structure, order of steps, test margins by the P3 rule), each logged and listed in the report. Everything else is parked.

## Permissions granted at intake

- Permission mode: auto. The 74 `ask` rules are NOT lifted: a command that matches one is parked or done another permitted way only if the rule does not cover it.
- Download, approved: `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (1,664,293,760 bytes, meta-models/Muse-Glimmer-1.5-30B-GGUF at 916bf4e6, sha256 7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827) into `~/models/glimmer/mmproj-meta-int4/`.
- Keep-awake requested for this session.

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
