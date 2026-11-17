# Implementation notes

- T1 was documentation-only. Read original spec 58 handover/spec/tasks/implementation notes and inspected current source in `/Users/zayaantaha/.kaplumba/dev/wt-58-cpu` (CPU split runtime) and `/Users/zayaantaha/.kaplumba/dev/wt-58-int` (shared MoE slab header). Original evidence under `/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact` was read-only.
- Both named source worktrees existed, unlike initially presumed alternate paths. No builds, model loads, or benchmarks were run.
- Row split recommendation is an experiment design only. Exact accumulation order must be preserved within each output row; its throughput, contention and memory outcome are unknown.
- Amendments and historical measurements quoted in report are copied from spec 58; they are not freshly verified or additive wall-time estimates.
- T2 correction: T21b is accepted under Amendment 5 despite 3/5 paste5k pairs because its bitwise microbenchmark uses the alternate gate and model paired median is non-regressing; R9b estimate is explicitly −0.47 s in T10b notes but remains unmeasured and requires recalibration. Amendments 7/8 are in `spec.md`, not the frozen handover.
