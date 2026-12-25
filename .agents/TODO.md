# To-do

Kept by people and agents together. One line per item; delete an item when it is done.

## Remember

Things the user asked to keep for later.

- [ ] 2026-12-19 — Objective 2: Mistral NemoChonk Nano, abliterated/uncensored quants are out since 2026-12-17 (95B-A7B: 29-53 GB); neither upstream nor the M1 fork supports it, so no Splash oracle (plan P8)
- [ ] 2026-12-20 — P10: evaluate faster M1 kernels and training-free activation sparsity (TEAL-like: calibrated per-tensor thresholds, sparse matvec skipping near-zero activations), one or both; they stack. Glimmer first (dense, bandwidth-bound: PR #186 got ~22 tok/s vs ~23 bound without draft)

## Open items

Missing or left-over work noticed by agents, outside the task they were doing.

- [ ] 2026-12-25 — P9 (Muse Glimmer 1.5) is unblocked: splash-m1 1.9.1-m1.1 (353ce8f3) supports it with its DFlash2 draft, 48 tok/s on M1 Max by its release notes. Needs the user's yes: the GGUF, the new splash-m1, the new pins
- [ ] 2026-12-25 — Time M6 on splash-m1 1.9.1-m1.1: its notes give 4-10 % faster single decode than 1.8.2-m1.1 on Qwen4, so our lead over 1.8.2-m1 may be gone
