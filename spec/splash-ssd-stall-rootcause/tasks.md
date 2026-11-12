# tasks
- [x] T1 Worktree agent/ssd-stall at ~/.kaplumba/dev/wt-ssd-stall (base c7cb5b0), built. Ledger read.
- [ ] T2 SPLASH_SSD_TRACE per-read trace: NOT BUILT. Existing counters were enough for the aggregate result; per-read p50/p99 and gaps remain open.
- [x] T3 Stack-config timeline and counters: c_1 (14.16 tok/s) plus readers4, readers16, specoff. evidence/*-summary.txt.
- [x] T4 Q5 experiments: reader count 4/8/16 (no gain), speculation off (-5.4%), ssdbench on current packed file (4.3-4.6 GB/s flat in QD). evidence/ssdbench-current.txt.
- [x] T5 Reconcile Q6, evidence/report.md, ranked fixes, ledger entries (in report.md; to append to tried-ledger.md).
