# Autopilot report — cycle cost

2026-12-25, sessions: 1. Goal: beat splash-m1 (83.6 tok/s mean on the 20 oracle texts), then towards 100 — **reached**: 91.7 tok/s, same tokens as without the draft. The 100 is not reached; every lever of the brief was measured, what each gave is below.

| tok/s (`m6_speculate`) | before | after |
|---|---|---|
| 20 texts, mean | 80.6 | **91.7** |
| 4K | 45.6 | **56.0** |
| 8K | 45.8 | **46.3** |
| drawn, mean | 74.2 | **82.0** |
| 20 texts without draft | 36 | **41.9** |

splash-m1's 83.6 was measured on 2026-12-24 and not again in this run; there is no figure for it at 4K and 8K here.

## Done

| Lever | Commit | Mean of the 20 texts |
|---|---|---|
| Wide tile for the long Q8_0 and F16 projections, hyper-connections in fewer passes | `48df3be` | |
| Experts' rows read in place | `c20a490` | |
| One pass for the route of an exact MoE step | `6a2d1eb` | 80.6 -> 89.4 with the two above |
| GDN spine in half as many SIMD groups | `dcfd07c` | -> 90.8 (scratch bench) |
| The GPU starts on the first two layers while the host puts the rest together; `CYCLE_COSTS` measured on whole cycles | `cdcc4d5` | -> 91.5 to 92.5 (scratch bench) |

Measured and not kept:

- Tiles for 1-4 rows: slower than the wide tile (220 GB/s at best against 267-280).
- Other splits of the hyper-connections and of the Q8_0 projections, weights loaded ahead, a concurrent encoder, other kernels for the output head: nothing measurable.
- Other rules for when to stop guessing: at most 0.6 % on the texts, nothing at 4K-8K.
- Suffix lookup, offline: 0-2 %.

Measured or estimated, not built:

- MTP head, offline: its first guess is right 69 % of the time at 4K, 64 % at 8K, 80 % on the texts. Simulated: 59-67 tok/s at 4K, 50-52 at 8K, 76-83 on the texts, where the present draft does better.
- Draft head in 4 bits: about +0.9 tok/s estimated, against some acceptance.

Missing for 100: about 3 ms of a cycle of 37.8, or 3.78 tokens a step instead of 3.49.

## Evidence

All on `cdcc4d5`, the last code edit:

- `mingo test` → passed; `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt --check` → clean
- `m6_speculate` → passed, figures above; `m6_rows` → passed (exact mode holds)
- `m6_teacher` → passed (1853 s); `m6_needle` → passed before the first change (1795 s) and again after the last (1740 s)
- `m6_ops` 12/12, `m6_gdn` 4/4, `m6_attention` 8/8, `m6_moe` 5/5, `m6_graph`, `m6_draft`, `m6_capacity`, `m6_decode`, `m6_resume`, `m6_serve` → passed
- `m6_prefill` → passed; 728 to 736 tok/s at 2K once warm, 683 at 8K, 628 at 32K, 587 at 128K: about 0.5 % under the last figures (687, 632, 591), taken as unchanged

## Decisions taken (policy: minor)

- The present rule for how many guesses to try stays: the simpler one gained only noise.
- The MTP head was not built: it does nothing for the 20 texts and needs a second draft with its own KV and states. Proposed as a task of its own.

## Decisions needed to resume

none

## Parked or left

- `crates/splash-metal/examples` is an empty folder I made; `rmdir` is behind an ask rule. Git ignores it, it blocks nothing.
- Which version of Qwen's MTP weights the M6 file holds (they were updated on 2026-12-07) is not known.

## What went wrong

- The first offline MTP figures (13-29 %) were wrong: the embedding was decoded with its nibbles in the wrong order. Fixed, and the layer code checked against the GPU on layer 39.

## Next

- MTP head as the draft at 4K-8K: the task card proposed in the session.
- For 100, better guesses: knowing in advance which ones are kept would give 103.8 tok/s with today's cycles.
