# Tasks

- [ ] T1 — Luna performs a read-only source/test audit of the M8/M32 gate/up and down paths, then proposes at most one exact scheduling change. Report file/line, accumulation-order invariant, tests that truly reach each pipeline, memory risk, and focused build/test command. No build, GPU, model, service, or code edit.
- [ ] T2 — After coordinator review, Luna implements one accepted candidate and its focused exact-output test in an isolated source worktree. Files touched, intent, and test command must match the amended spec.
- [ ] T3 — Coordinator independently runs the exact test, deliberately sabotages the changed path to prove failure, restores the source, runs relevant regression tests, and verifies the source build ID.
- [ ] T4 — Coordinator runs interleaved source-matched profile and Studio baseline/candidate measurements with exact model, BF16 KV, sampler, 8 GiB cap and context; records all three decode categories, four cold-prefill lengths, current/peak footprint, and spread.
- [ ] T5 — Verify unchanged Studio stream/stop/follow-up on a passing candidate, or restore the original service if any gate fails. Commit the final step and report whether the overall 100/1,000 goals pass.
