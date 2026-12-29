# To-do

Kept by people and agents together. One line per item; delete an item when it is done.

## Remember

Things the user asked to keep for later.

- [ ] 2026-12-19 — Objective 2: Mistral NemoChonk Nano, abliterated/uncensored quants are out since 2026-12-17 (95B-A7B: 29-53 GB); neither upstream nor the M1 fork supports it, so no Splash oracle (plan P8)
- [ ] 2026-12-20 — P10: evaluate faster M1 kernels and training-free activation sparsity (TEAL-like: calibrated per-tensor thresholds, sparse matvec skipping near-zero activations), one or both; they stack. Glimmer first (dense, bandwidth-bound: PR #186 got ~22 tok/s vs ~23 bound without draft)

## Open items

Missing or left-over work noticed by agents, outside the task they were doing.

- [ ] 2026-12-25 — Beat splash-m1 1.9.1-m1.1 on real use: it decodes M6 at 91.8 tok/s on the 12 prompts, ours 89.1 since its newer MMA tile (2026-12-29; 87.6 before); on the 20 texts ours is ahead (93.3 against 90.4). Next lead: its `moe_gguf_mma.metal` (pair-table codes, 32-bit store offsets, early loads; needs `MOE_CONSTANT_STAGED_ONLY`, 7 in its ABI, 6 in ours), then `CYCLE_COSTS` measured again
- [ ] 2026-12-29 — Glimmer's quality, seed 2: stopped at about 14 of 180 answers per server (about 11 h of GPU each left); `quality.py ask … --seeds 1 2` goes on from them, then `compare glimmer-ours glimmer-m1 --seeds 1 2`
- [ ] 2026-12-29 — Glimmer, optional: spares beside the chain (6d, +3 to 6 % simulated); decoded pictures kept between turns; time to the first token after a picture measured again with the faster encoder and tile
- [ ] 2026-12-29 — `splash serve`, for the user to decide: count the stop token in `completion_tokens` as splash-m1 does; a client that leaves during a long Glimmer prompt or picture frees the engine only after 20 to 45 s; a few slow clients can hold the 1 GiB for request bodies (503 for the others)
