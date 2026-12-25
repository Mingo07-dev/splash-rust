# Autopilot log — cycle-cost

Dated lines, newest last; supersede, never rewrite.

- 2026-12-25 — run started
- 2026-12-25 — intake answered in the user's message (see brief); keep-awake granted; m6_needle started, output in target/exp/cc_needle.txt
- 2026-12-25 — m6_needle: 128K passes at depths 10, 50 and 90 % (228-232 s each); 512K still running
- 2026-12-25 — m6_needle passed (128K at 10/50/90 %, 512K at its middle); GPU free, benchmarks started
- 2026-12-25 — wide tile (Q8_0/F16), fused hyper-connections and the MoE rows read in place are written; m6_ops 12/12 and m6_moe 5/5 pass after two fixes (in-place rows only for the exact kernels; the fused combine as an fma)
- 2026-12-25 — committed 48df3be (wide tile, fused hyper-connections) and c20a490 (MoE rows in place); verify of 8 rows 40.0 -> 36.2 ms, of 1 row 25.5 -> 21.9
- 2026-12-25 — fused MoE route (unit D): 0.3-0.6 ms a cycle at every row count, kept; CYCLE_COSTS now 27.4 .. 41.2; m6_speculate running, 19 of 20 texts average 89.2 tok/s
- 2026-12-25 — parked: `rmdir crates/splash-metal/examples` (an empty folder I made; ask rule). Blocks nothing, git ignores it
- 2026-12-25 — unit D committed; m6_speculate passes: 89.4 mean (goal 83.6 met), 80.5 drawn, 53.6 at 4K, 45.3 at 8K; m6_rows, clippy, fmt pass
- Narrow tiles (1-4 rows), measured on `projection_bench`: reading alone 340 GB/s; the wide tile 267-280; a scalar one-row tile 220 at best, two rows 136. No gain: closed.
- Hyper-connections: 32/64 splits of the down projection (faster alone, 20 us against 29), norm with 512/1024 threads: no difference in a whole verify (A/B, within 0.2 ms). Closed.
- Narrower draft head, constant-rate cut, verify started in parts: see plan Results.
- 2026-12-25 — GDN spine in 16 SIMD groups (dcfd07c) and the first two layers started early (cdcc4d5, CYCLE_COSTS now medians of whole cycles): 89.4 -> about 92 tok/s, same tokens
- 2026-12-25 — decision: the ratio rule for how many guesses to try stays; a constant rate gave 0.6 % on the texts and nothing at 4K-8K
- 2026-12-25 — MTP head measured offline: 69 % at 4K, 64 % at 8K, 80 % on the texts. Decision: not built in this run (nothing for the 20 texts, a second draft with its own states); proposed as a task of its own
- 2026-12-25 — read llama.cpp's public `qwen4exp.cpp` for the MTP block's layout; nothing installed, nothing copied
- 2026-12-25 — final checks on cdcc4d5 started (target/exp/cc/final.txt)
- 2026-12-25 — queued after them, one at a time (target/exp/cc/final2.txt): m6_decode, m6_resume, m6_graph, m6_draft, m6_capacity, m6_serve, m6_needle
- 2026-12-25 — checks restarted at 07:00: `mingo test` run by itself (passed, 82 s), then the queue
- 2026-12-25 — every check on cdcc4d5 passes, m6_needle rerun too: 91.7 mean, 82.0 drawn, 56.0 at 4K, 46.3 at 8K; prefill unchanged (m6_prefill)
- 2026-12-25 — AGENTS.md, handoff and plans updated, report.md written, run stopped
- 2026-12-25 08:29 — run ended
