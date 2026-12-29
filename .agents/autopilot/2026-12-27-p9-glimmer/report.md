# Autopilot report: p9-glimmer

2026-12-29, sessions: 3 (2026-12-27 to 2026-12-29). Goal: slices 1 to 8 of `.agents/plans/2026-12-19-rust-port/p9-glimmer.md`, its six checks with evidence: **reached**.

## Done

- Muse Glimmer 1.5 30B in `splash generate` and `splash serve`: graph, ring KV, DFlash2 draft, template, reasoning, tool calls, pictures (`5f20119` to `378cf04`; the commits of each slice are in the plan).
- After the checks: pictures seen before are not encoded again (`7925558`), a faster encoder (`83d01a8`), splash-m1 1.9.1's prompt and expert tile for both models (`2ebc7f4`).
- All on `dev`, not pushed; `main` untouched.

## Evidence

| Check | Result |
|---|---|
| 1. Upstream's best tokens, 20 texts | `glimmer_teacher`: 0 of 5,028 rows differ, on upstream's own tiles. With the wide decode tile 24 rows differ, all near ties (0.132 at most) |
| 2. Greedy with the draft = without | `glimmer_speculate` passes: 20 texts, 4K, 8K, past the ring's end |
| 3. Decode above splash-m1 | 32.2 tok/s on the texts against 24.5; 31.8 at 4K and 27.9 at 8K against 25.9; 28.6 drawn |
| 4. Needle and memory | `glimmer_needle`: found at 32K and 128K, 19.82 GB at the peak with the draft (bar 20) |
| 5. M6 unchanged | `m6_teacher`: logits off by 0 to 524,288 tokens; `m6_draft`, `m6_serve`, `m6_speculate` pass; faster than before |
| 6. Pictures as splash-m1 | Pixels, prompts and refusals equal; `glimmer_pictures`: 19 of 24 answers whole, five part at near ties (0.113 at most) |

- `cargo test --workspace`, clippy and fmt pass on `2ebc7f4`.
- What the newer tile gave (tok/s, before and after): Glimmer's prompts at 8K 107.4, 118.7 (splash-m1 about 117); M6's 688, 756; M6 decoding the texts 91.8, 93.3, real use 87.6, 89.1. Glimmer's decode at 8K went from about 28.5 to 27.9.
- Run before the newer tile and not again after it: `glimmer_needle`, `glimmer_resume`, `glimmer_serve`, `m6_serve`, `glimmer_decode`, the pictures.
- Quality, one seed, 180 answers a server, ours / splash-m1: coding 79.2 / 83.3 %, maths 88.5 / 90.4, tools 97.5 / 95.0 (equal within noise); refusals 90 / 100, Italian 90 / 95 (20 each: too few to tell). In all 159 against 164 passes; no real refusal.
- First token after a picture, before the faster encoder and tile, ours / splash-m1: 3.03 / 2.24 s (77 tokens), 7.33 / 7.06 (391), 64.7 / 70.5 (4,096). Not measured again.
- 129,982 tokens with the largest picture: 22.5 GB at the peak, 27 min.

## Decisions taken (policy minor)

- Pictures: PNG, WebP and GIF through ImageIO, an own JPEG decoder, no new crate; data URLs only, no PDF or video; one picture read at a time; damaged GIF and JPEG refused where upstream answers about what is left; JPEG of 32 to 64 Mi pixels refused; `--language-only` wins over `--mmproj`; Qwen4 ignores `--mmproj` and says so; `generate` takes no pictures.
- Rows of seen pictures kept up to 256 MiB, and forgotten with another `cache_salt`.
- Glimmer keeps 4 copies of its states (M6 8), and its embedding table stays in the mapped file, for the 20 GB.
- Near ties up to 0.15; the wide decode tile although its bits are not upstream's.
- Server: the eleven defaults of `p9-server-notes.md`; long words split in bounded time; template work capped (`fuel`); Glimmer waits 1 s at a stop, M6 10; some error texts now upstream's, for M6 too; `libc` is a direct dependency of the tokenizer.
- Prompt steps stay at 2,048 tokens.
- 6d (spares beside the chain) not built: check 3 was met without it.
- Quality with one seed, in turns of 15 minutes; the second stopped at about 14 of 180 answers a server, with about 11 h of GPU each left. The answers are kept.
- The MMA tile of splash-m1 1.9.1-m1.1 in place of 1.8.2's, for both models.

## Decisions needed to resume

None for this run. For the user, when convenient:

- `completion_tokens` leaves out the stop token, splash-m1 counts it. Options: align (M6's numbers change too) / leave.
- A client that leaves during a long Glimmer prompt or picture frees the engine only after 20 to 45 s. Options: smaller steps (1,024 rows cost 0.5 % of prompt speed) / leave.
- A few slow clients can hold the 1 GiB for request bodies, and the others get 503. Options: a tighter time limit / leave (loopback only by default).
- Damaged GIF and JPEG. Options: keep refusing (proposed) / answer about what is left. A cut WebP is accepted by ImageIO, with black rows.

## Parked or left

- Cleanup that needs the user's yes, 26 GB in the run's scratchpad: nine worktrees (`wt-*`; in each `testdata/oracle` is a link to the real data: unlink it first), `serve-index*`, `sec-image.*` (its `testdata` too is a link), logs; and the branches `p9-*`, all their work on `dev`.
- LLMBar was never started with this server: its settings are the user's.
- Optional work is in `.agents/TODO.md`.

## What went wrong

- 83d01a8 and earlier notes said 20 of 24 picture answers whole: it is 19 (`bee9cde`).
- For two minutes on 2026-12-27 two big models were in memory together, a subagent's mistake; no harm.
- The 5-hour limit cut subagents off three times; their uncommitted work was read before it went on.
- `quality.py compare` failed on one seed: fixed (`520537f`).
- A cherry-pick began after a refused merge: aborted, nothing lost.
- Suite, to report: `mingo autopilot resume` from a new session leaves the old one as the owner; the Stop hook once asked for tests with no file changed.

## Next

- M6 on real use is still 3 % behind splash-m1 1.9.1 (89.1 against 91.8): port its MoE kernels (`.agents/TODO.md`).
- Then P8 (NemoChonk) or P10.
