# Autopilot brief — 512k-vision-public-models

Started 2026-12-31. Host: claude, permission mode: auto.

## Goal

splash-rust ready for a Reddit post, and the post drafted (the user publishes it). In this order:

1. **Context 512K** (524,288 tokens) for Muse Glimmer and NemoChonk, as Qwen4 has. Done when: kernels and KV checked past
   131,072 (oracle rows or CPU reference where the oracle does not fit), a needle found at 256K and near 512K, peak memory
   and prefill speed recorded, defaults and README follow. A limit that cannot be met is reported with its measured cause.
2. **Pictures** for Qwen4 (projector `qwen3vl_merger`, unsloth `mmproj-BF16.gguf`) and NemoChonk (ISTA-DASLab `mmproj-*`,
   llama.cpp is the reference: iansltx's engine is not known to have it). Done when: encoder matches its reference within a
   bar fixed beforehand, `splash serve --mmproj` answers about real pictures, unsupported input is refused with a clear text.
3. **A public Qwen4** runs: unsloth/Qwen4-35B-A3B-GGUF `e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda`, UD-Q4_K_XL first (two
   parts, the second the n-gram table: split GGUFs must load). Ours is not published. Done when: generate and serve run it with
   the DFlash2 draft, checked against splash-m1 on the same file, and the README names it.
4. **The two models of the leaderboard** run, with drafts and pictures:
   - ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF `e91443894077fb5c48c426c242fe05e277bf9137`, **IQ3_XXS** (user's choice).
   - meta-models/Muse-Glimmer-1.5-30B-NVFP4 `10be8b0abc62ea899ac715f7d9ad29517b203604` (safetensors; its draft NVFP4-assistant).
   **Uncensored/abliterated versions: dropped by the user for now.** Do not make or download any.
5. **Which of the two is better**, stock files, rule fixed before measuring: quality (code, maths, tools, Italian, agent
   tasks), tok/s, and **wall time to finish a task** with the tokens it took (thinking included), each at its recommended
   effort. Report time per task solved, failures included.
6. README/CHANGELOG/AGENTS.md follow; tests, clippy, fmt pass; push; **Reddit post draft** in English: a Rust version of
   Splash for M1/M2 (tested on one M1 Max: say so), unofficial, results easy to read (speeds, code, maths, agent), no kernel
   talk, where splash-m1 is ahead said openly, written with AI help said openly, active co-maintainers wanted.

## Limits and rules

- Local commits on `dev`, one per unit of work. At the end, all checks passed: push `dev`, fast-forward and push `main`.
- Never post on Reddit or Hugging Face, open issues or PRs elsewhere, or upload a model.
- One model in memory at a time; GPU jobs only through `.agents/plans/2026-12-19-rust-port/scripts/gpu.py` (it rests the Mac).
- Downloads: only the files named above and their drafts and projectors, pinned revision, sha256 checked. Keep 20 GB free.
- Deleting: only `~/models/nemochonk/r3-libershift` (user's yes) and files this run downloaded.
- Weekly usage: stop at 85 %, handoff from 80 %.
- Never run a model repository's code. Reference engines only as `AGENTS.md` allows.

## Tools

Subagents and sub-sessions: yes. External LLM: `llama` (local Qwen) only, and never while the GPU measures. Browser: yes, reading.

## Decision policy

minor: decisions that change neither the project nor the goal are taken, logged and listed in the report; the rest is parked.

## Permissions granted at intake

Permission mode auto. Keep-awake held. The 74 ask rules are NOT lifted: a command that matches one is denied and parked, never done another way.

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
