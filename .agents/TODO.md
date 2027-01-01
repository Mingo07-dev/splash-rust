# To-do

Kept by people and agents together. One line per item; delete an item when it is done.

## Remember

Things the user asked to keep for later.

- [ ] 2026-12-31 — CI passes since `e75581c`, but its `gpu` job stays red: a hosted Mac's virtual GPU has no residency sets (`newResidencySet` fails). Going on without residency where it is missing might let more of the tests run there
- [ ] 2026-12-30 — M6's GGUF is a local mix, not published, so nobody else can run Qwen4 as we do: publish it or try a published file (a single GGUF, n-gram table in IQ4_NL)
- [ ] 2026-12-20 — P10: evaluate faster M1 kernels and training-free activation sparsity (TEAL-like: calibrated per-tensor thresholds, sparse matvec skipping near-zero activations), one or both; they stack. Glimmer first (dense, bandwidth-bound: PR #186 got ~22 tok/s vs ~23 bound without draft)

## Open items

Missing or left-over work noticed by agents, outside the task they were doing.

- [ ] 2026-12-30 — NemoChonk towards 80-90 tok/s (52.2 now): 2.53 tokens a step of 46.7 ms; a step is mostly its weights read (Q8_0 projections 12.9 ms, experts 8.7 at 1 row, 17.2 at 3), so what is left is guesses kept: a draft trained on this build, or the MTP block
- [ ] 2026-12-30 — iansltx's engine has the race we fixed in our port of `nemo_dsa_topk_decode_step` (a missing barrier): report it upstream (needs the user's yes)
- [ ] 2026-12-30 — Device::profile overstates some short kernels (`nemo_moe_route` 3.8 ms a step against 0.3 alone): check a kernel alone before tuning it
- [ ] 2026-12-25 — M6 on real use, postponed (user, 2026-12-29): splash-m1 1.9.1-m1.1 is ahead (91.8 to 92.4 tok/s, ours 89.1) by two agent prompts of the 12, whose answers it copies from the context (prompt lookup) past their real end; its MoE kernels give about 1 %, lookup with steps of up to 16 rows +3 to 4 % simulated. Unfinished work: local branch `m6-moe-191`, notes in `.agents/plans/2026-12-29-m6-moe-191/notes.md`
- [ ] 2026-12-29 — Glimmer's quality, seed 2, postponed: stopped at about 14 of 180 answers per server (about 11 h of GPU each left); `quality.py ask … --seeds 1 2` goes on from them, then `compare glimmer-ours glimmer-m1 --seeds 1 2`
- [ ] 2026-12-29 — Glimmer, optional, postponed: spares beside the chain (6d, +3 to 6 % simulated); decoded pictures kept between turns; time to the first token after a picture measured again with the faster encoder and tile
- [ ] 2026-12-29 — `splash serve`: a few slow clients can hold the 1 GiB for request bodies (503 for the others); left while it listens on loopback only
- [ ] 2027-01-01 — Qwen4 pictures: a nearly black 16-bit grey picture is clipped to 96 % white before the model sees it, as splash-m1's preparation does and ours copies (`grey16` of the picture oracle): decide whether to part from upstream there
