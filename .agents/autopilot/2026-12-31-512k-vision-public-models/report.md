# Autopilot report — 512K context, pictures, public models

2026-12-31 to 2027-01-02, one session and its subagents. Goal: ready for a Reddit post, and the post drafted —
**reached, but for one thing:** NemoChonk's context stays at 131,072 tokens.

## Done
- **Pictures** with Qwen4 and NemoChonk (`c773e5f`). Largest picture to the first token: 16 s and 23 s.
- **Public Qwen4**: unsloth's UD-Q4_K_XL, split in two files, runs as it is, 95 tok/s with the draft (`d4fdf2f`).
- **The leaderboard's two models** run as published, with their drafts: NemoChonk GSQ-RCO IQ3_XXS 49 tok/s, Muse Glimmer
  NVFP4 26.5 (`d4fdf2f`, `4b8d3fa`).
- **Context 512K** with Muse Glimmer (`e62430e`): fact found at 262,144 and 524,288 tokens, 25.6 GB at the peak.
- **Comparison** (`36f31b5`, README): quality equal within noise, NemoChonk better by the rule fixed beforehand, 317 s per agent
  task solved against 615. Glimmer solved 12 of 12, NemoChonk 10; the other 80 items 79 each. One seed.
- README, CHANGELOG, AGENTS.md; Reddit draft: `reddit-post.md` in this folder (kept out of the repository).
- Pushed: `dev`, then `main` fast-forwarded to it.

## Evidence
- `cargo test --workspace` on dev `e62430e` → 791 passed, 0 failed, 162 ignored (they need a real model or other files); clippy and fmt clean.
- `agent.py compare nemochonk-gsq glimmer-nvfp4` → 10/12 and 12/12, p = 0.500; `contest-*.out` in this folder.
- Glimmer: logits equal to upstream's (difference 0) to 163,840 tokens; `glimmer_needle` exit 0.
- Figures and checks of each part: `log.md`.

## Decisions taken (policy minor)
- Uncensored builds left out, as the user said at intake.
- `api-client` and `tool5` are arguable tasks: both counted as failed; without `api-client` the verdict is the same.
- Qwen4 pictures: a nearly black 16-bit grey one stays clipped to white, as splash-m1 does; named in the changelog.
- NemoChonk follows a picture's EXIF orientation and resizes as Mistral does; Qwen4 refuses JPEGs above 67M pixels.
- Glimmer's NVFP4 got its own faster kernel before the comparison (23.4 to 26.5 tok/s), with the same logits.

## Decisions needed
- **Offer 524,288 tokens with NemoChonk?** Options: keep 131,072 / offer it and name the missed check. Our best token differs from
  the engine's in 17 of 514 rows, bar 14; the engine differs from itself in 12 or 22, by how its prompt is cut. Facts are
  found at 256K and 512K, 43.3 GB at the peak. No fault found, but 8 of the 17 rows and a slow drift of the recurrent
  state were not checked. Recommended: offer it, naming the check. Blocks nothing.
- **Clean-up**: three worktrees of finished agents (13.6 GB) and the scratch folders `src`, `gtarget`, `cut` (0.8 GB).

## Not verified
- Any Mac other than this M1 Max.
- NemoChonk GSQ-RCO as a whole and Glimmer's NVFP4 draft against another engine: none here reads them.
- Glimmer's logits past 163,840 tokens; its NVFP4 file with long prompts or pictures; a 512K prompt read in one go (three hours
  is an estimate).
- NemoChonk's pictures against another engine; pictures with very long prompts.
- Known failing model test, not loosened: `glimmer_draft` on the NVFP4 file, at one near tie.

## What went wrong
- The first contest start was void (the sandbox refused here-documents): fixed (`6de4a6d`), started again from zero.
- An agent waited from 07:49 to 13:08 on a permission prompt for `rm -r`.
- mingo-core 2.19.1, Stop hook "Code changed since the last passing test run": it files a test run under the session's
  folder, not under the tree tested, so a pass on dev did not clear it while the session stood in a worktree. Not patched.

## Next
- Post the draft, then answer the first testers. Suggested GitHub topics: `llm`, `local-llm`, `inference`, `rust`, `metal`,
  `apple-silicon`, `speculative-decoding`, `openai-api`.
