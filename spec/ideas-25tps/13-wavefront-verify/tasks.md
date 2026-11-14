# tasks

- [x] T1 trace-based simulation of early-abort savings. Files: `tools/wavefront_sim.py`. Done in commit (see implementation_notes.md). Test: script runs offline on `server-cycle-trace.log`, prints both acceptance sets and both lag bounds.
- [x] T2 gate >=15% step time saved. RESULT: FAIL. 0.4-1.1% of cycle (90/61/35), 0.7-1.9% (72/53/40). Kill condition met; T3-T4 not started.
- [ ] T3 scheduler change: per-position layer progress, read cancellation (NOT STARTED, gated by T2)
- [ ] T4 exactness tests + ABAB x3; commit (NOT STARTED, gated by T2)
