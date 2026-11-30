# Tasks

- [x] T1 — Luna audited M8/M32 gate/up and down source, reduction/rounding invariants, production dispatch reach, test gaps, and a low-risk swizzle hypothesis. Report: `t1_source_audit.md`. No model, build, test, or source edit. Commit: `8ae80dfb`.
- [ ] T2 — Luna implemented the one diagonal permutation and production M8/M32 pipeline assertions in the isolated source worktree; coordinator review is recorded in `t2_worker_report.md`. Pending T3 compile/GPU verification; no code commit yet.
- [ ] T3 — Blocked at build setup: this Mac has only Command Line Tools (`xcode-select -p` → `/Library/Developer/CommandLineTools`); `xcrun -sdk macosx metal` fails because Apple's Metal compiler is not installed. After a full Xcode toolchain is available, run the exact test, sabotage/revert, regressions, and verify source build ID.
- [ ] T4 — Coordinator runs interleaved source-matched profile and Studio baseline/candidate measurements with exact model, BF16 KV, sampler, 8 GiB cap and context; records all three decode categories, four cold-prefill lengths, current/peak footprint, and spread.
- [ ] T5 — Verify unchanged Studio stream/stop/follow-up on a passing candidate, or restore the original service if any gate fails. Commit the final step and report whether the overall 100/1,000 goals pass.

- [x] T3a — Evaluate the blocked scheduling candidate using the runtime Metal compiler and a scratch-only synthetic fixture. Record compilation, exactness and per-shape timings before considering a model run.
