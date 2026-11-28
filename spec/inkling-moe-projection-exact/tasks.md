# Tasks

- [x] T1 — Luna audited M8/M32 gate/up and down source, reduction/rounding invariants, production dispatch reach, test gaps, and a low-risk swizzle hypothesis. Report: `t1_source_audit.md`. No model, build, test, or source edit. Commit: pending.
- [ ] T2 — After coordinator review, Luna implements one accepted candidate and its focused exact-output test in an isolated source worktree. Files touched, intent, and test command must match the amended spec.
- [ ] T3 — Coordinator independently runs the exact test, deliberately sabotages the changed path to prove failure, restores the source, runs relevant regression tests, and verifies the source build ID.
- [ ] T4 — Coordinator runs interleaved source-matched profile and Studio baseline/candidate measurements with exact model, BF16 KV, sampler, 8 GiB cap and context; records all three decode categories, four cold-prefill lengths, current/peak footprint, and spread.
- [ ] T5 — Verify unchanged Studio stream/stop/follow-up on a passing candidate, or restore the original service if any gate fails. Commit the final step and report whether the overall 100/1,000 goals pass.
