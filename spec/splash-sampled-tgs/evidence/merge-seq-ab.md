# merge / seq sampled A/B (cand12, 1024 sampled tokens, keep-lane, draft-match sampler)

| Arm | Rep1 | Rep2 | Rep3 | Median tok/s | MB/tok | hit | drafted/accepted | hash (rep1 / rep2 / rep3) |
|---|---|---|---|---|---|---|---|---|
| A f2 | 13.50 | 13.65 | 13.44 | 13.50 | 277 | 0.804 | 619/404 | 96b1babdabe7 / 96b1babdabe7 / 96b1babdabe7 |
| B f2m | 8.68 (1B, overlapped make) | 8.75 | - | 8.72 | 317-318 | 0.804 | 619/404 | 96b1babdabe7 / 96b1babdabe7 / - |
| C seqm | 9.34 | - | - | 9.34 | 296 | 0.799 | 597/430 | 09aa48daccc1 / - / - |
| D seq | 14.20 | 14.25 | 14.35 | 14.25 | 261-268 | 0.782-0.795 | 622/474, 605/442, 647/473 | a860c74f7271 / 73a547fda17a / 67b56fe7e025 |

- Exactness A vs B: identical hashes in both reps. Merge is output-neutral here. Merge is slower: about -35% (8.7 vs 13.5 to 13.6 tok/s), with MB/tok up about 15%.
- Exactness C vs D: MISMATCH in rep 1 (09aa48daccc1 vs a860c74f7271). D is also not self-consistent across reps (three different hashes), so the seq arm is not reproducible run to run. This mismatch cannot be attributed to merge alone; the C/D pair needs a same-seed repeat before any claim.
- Arms 2C, 3B, 3C were skipped on coordinator instruction after B was confirmed -35% in two reps.
- Peak memory: the status JSON memory_audit has only scope "startup_warmup" (categorized_bytes about 14.99 GB, identical across arms, except 3D at 14.88 GB). It is not a peak-footprint measurement. Peak footprint was not measured in this sweep.
- Build overlap: run 1B overlapped a real `make` (Xcode make, sampler.log 13:20-13:23) and is contaminated; drop it from speed comparisons. No other run overlapped a build (the first sampler pattern was a false positive, fixed at 13:10:34). The B slowdown in rep 2 (2B, 13:38-13:41) has no build overlap, so the -35% is not build-caused.
- Runs executed: 1A-1D, 2A, 2B, 2D, 3A, 3D (11 runs). Quiet gate: no splash-engine, samp_run.sh or probe3 for 120 s before each run.
- Note from coordinator: "merge arms stopped early: confirmed -35% in 2 reps; likely cause in ~/.kaplumba/scratch/research/merge-slowdown.md".
