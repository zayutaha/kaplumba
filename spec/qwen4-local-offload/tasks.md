# Tasks

- [x] T1. Download and verify both pinned shards outside the repository. Aria2 reported successful SHA-256 verification on both files.
- [x] T2. Provide a guarded llama.cpp launcher. Verify executable flags and guard behavior without loading the model.
- [x] T2b. Add a streamed response probe for TTFT, server timings and greedy token IDs.

- [ ] T3. Establish repeated same-machine baseline and exact-output checks; include peak physical footprint, TTFT, prefill and decode measurements.
- [x] T4. Compare reference expert streaming and cache strategies (Splash Strata and llama.cpp forks); document which mechanisms fit Qwen4 and this Mac. Direct-read fork predates the pinned tensor schema; CUDA cache fork has no Metal backend; only compatible mechanisms remain candidates. Commit: `57df53b0`.
- [ ] T5. A/B one implementation/configuration change at a time under the 12 GB process-footprint cap; retain only exact-output profiles that improve measured speed.
- [ ] T6. Measure the best profile against the 90 generated tokens/s and 800 prompt tokens/s targets; keep iterating and document bottlenecks until reached or a hard limit is demonstrated.
- [ ] T7. Save the verified fastest profile and confirm whether oMLX can meet the same cap independently.
