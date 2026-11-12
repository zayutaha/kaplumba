# tasks
- [x] T1 Worktree + branch agent/ssd-stall (from agent/stack c7cb5b0, at ~/.kaplumba/dev/wt-ssd-stall, own build/), build clean (make -j8, 27 s). Ledger read (tried-ledger.md, r20/r23 SSD notes).
- [ ] T2 SPLASH_SSD_TRACE instrumentation: NOT STARTED. Not needed for the Q1-Q4 numbers so far: existing SPLASH_EXPERT_SERVICE_TIMING + status snapshots gave per-task queue/service times and byte counters.
- [~] T3 Trace runs on stack config: one 1024-token sampled run done (c_1, 14.16 tok/s, evidence/c1-stack-summary.txt). Per-step timeline derived from counters (no per-read timestamps yet). Q1, Q2 (partial), Q3 (partial), Q4 (partial) numbers in implementation_notes.md. Needs more runs.
- [ ] T4 Q5 experiments: BLOCKED. Probes SPLASH_SSD_READERS=4, SPLASH_EXPERT_READ_AHEAD=off were not run (auto-mode classifier denied further model runs as "interfering with workloads"). ssdbench on the current defragmented shard not run (disk I/O would perturb other agents' benchmarks).
- [ ] T5 Reconcile Q6; evidence/report.md; ranked fixes; ledger entries. NOT DONE.
