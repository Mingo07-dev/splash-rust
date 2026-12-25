# To-do

Kept by people and agents together. One line per item; delete an item when it is done.

## Remember

Things the user asked to keep for later.

- [ ] 2026-12-19 — Objective 2: Mistral NemoChonk Nano, wait for new abliterated/uncensored optimised quants (plan P8)
- [ ] 2026-12-20 — P10: evaluate faster M1 kernels and training-free activation sparsity (TEAL-like: calibrated per-tensor thresholds, sparse matvec skipping near-zero activations), one or both; they stack. Glimmer first (dense, bandwidth-bound: PR #186 got ~22 tok/s vs ~23 bound without draft)

## Open items

Missing or left-over work noticed by agents, outside the task they were doing.

- [ ] 2026-12-25 — Draft head in 4 bits (`af4g64`) in place of Q6_K: estimated 0.4 ms a cycle on common text, 1.6 with the whole head; may make the guesses worse, so measure tokens a step first (`.agents/plans/2026-12-25-long-draft/plan.md`)
- [ ] 2026-12-25 — Prompt logits move by 1-7 with the prefill's chunk size (equal to upstream's at 2048): cause not verified, the MoE or int8 passes suspected (same plan)
