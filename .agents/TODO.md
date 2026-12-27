# To-do

Kept by people and agents together. One line per item; delete an item when it is done.

## Remember

Things the user asked to keep for later.

- [ ] 2026-12-19 — Objective 2: Mistral NemoChonk Nano, abliterated/uncensored quants are out since 2026-12-17 (95B-A7B: 29-53 GB); neither upstream nor the M1 fork supports it, so no Splash oracle (plan P8)
- [ ] 2026-12-20 — P10: evaluate faster M1 kernels and training-free activation sparsity (TEAL-like: calibrated per-tensor thresholds, sparse matvec skipping near-zero activations), one or both; they stack. Glimmer first (dense, bandwidth-bound: PR #186 got ~22 tok/s vs ~23 bound without draft)

## Open items

Missing or left-over work noticed by agents, outside the task they were doing.

- [ ] 2026-12-25 — P9 (Muse Glimmer 1.5, build G1 Unbound): slices 1 to 5 done, slice 6 (memory at 128K with the draft, speed) next (`.agents/plans/2026-12-19-rust-port/p9-glimmer.md`); the projector for its vision slice is in `~/models/glimmer/mmproj-meta-int4/`
- [ ] 2026-12-25 — Beat splash-m1 1.9.1-m1.1 on real use: it decodes M6 at 91.8 tok/s on the 12 prompts (ours 87.6, 1.8.2-m1 87.4) and 90.4 on the 20 texts (ours 91.7); one run each. Find what changed between the two pinned sources
