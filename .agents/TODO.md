# To-do

Kept by people and agents together. One line per item; delete an item when it is done.

## Remember

Things the user asked to keep for later.

- [ ] 2026-12-29 — P8, NemoChonk Nano (objective 2; user 2026-12-29), in progress: plan `p8-nemochonk.md`, slices 0 and 1 done, next slice 2 (GDP, DSA, MoE, full stack); ask before downloading the DFlash2 drafts (slice 5)
- [ ] 2026-12-29 — Public release, after P8 (user), so that others may help: README (what works, speeds, how to get models and start), CONTRIBUTING, issue templates, CI without a model, a first version and tag, `main` fast-forwarded and pushed
- [ ] 2026-12-20 — P10: evaluate faster M1 kernels and training-free activation sparsity (TEAL-like: calibrated per-tensor thresholds, sparse matvec skipping near-zero activations), one or both; they stack. Glimmer first (dense, bandwidth-bound: PR #186 got ~22 tok/s vs ~23 bound without draft)

## Open items

Missing or left-over work noticed by agents, outside the task they were doing.

- [ ] 2026-12-25 — M6 on real use, postponed (user, 2026-12-29): splash-m1 1.9.1-m1.1 is ahead (91.8 to 92.4 tok/s, ours 89.1) by two agent prompts of the 12, whose answers it copies from the context (prompt lookup) past their real end; its MoE kernels give about 1 %, lookup with steps of up to 16 rows +3 to 4 % simulated. Unfinished work: local branch `m6-moe-191`, notes in `.agents/plans/2026-12-29-m6-moe-191/notes.md`
- [ ] 2026-12-29 — Glimmer's quality, seed 2, postponed: stopped at about 14 of 180 answers per server (about 11 h of GPU each left); `quality.py ask … --seeds 1 2` goes on from them, then `compare glimmer-ours glimmer-m1 --seeds 1 2`
- [ ] 2026-12-29 — Glimmer, optional, postponed: spares beside the chain (6d, +3 to 6 % simulated); decoded pictures kept between turns; time to the first token after a picture measured again with the faster encoder and tile
- [ ] 2026-12-29 — `splash serve`: a few slow clients can hold the 1 GiB for request bodies (503 for the others); left while it listens on loopback only
