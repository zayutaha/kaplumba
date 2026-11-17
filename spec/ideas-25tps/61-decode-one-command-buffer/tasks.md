# Tasks
- [x] T1 Feasibility map + event-wait microbenchmark (Codex). DONE: NO-GO for T2 as sketched.
  Map: 7 NEEDS CHANGE, 0 MOVABLE, 0 BLOCKED. Blocker: CPU-written buffers consumed after an in-buffer event wait may
  read stale GPU cache lines (runtime/metal/MetalBackend.mm:1228-1234, 1273-1279). Microbench V1 median idle 125.25 us
  per boundary (MEASURED); V2 3.38 us is an aggregate proxy, not a per-boundary median (per-boundary timestamps
  unsupported on M4 Pro). Derived saving 5.73 ms/cycle, unproven. Details: feasibility.md; source commit 215d669 on
  agent/decode-61 (worktree); evidence/t1/.
- [ ] T2 Prototype + gates (Codex), only on GO. Not started (T1 is NO-GO).
- [x] T1b Visibility stress test (decides GO). DONE: GO on the tasks.md rule (0 stale reads in all 8 configurations,
  100,032 boundaries each; sabotage skipped write -> 5 mismatches). Fastest correct: one CB per cycle, no flush, no early
  read; idle 123.1 us/boundary (DERIVED proxy). CAVEATS in feasibility.md "Coordinator note": the timing gain is not
  established (B case shows none), the proxy disagrees with T1's proxy, and payloads are tiny. Source commit on
  agent/decode-61 (worktree), evidence/t1b/.
- PARKED by coordinator 2026-11-17: T1b shows zero stale reads (small payloads) but the timing gain is ~1.5 ms/cycle
  DERIVED (~1%), and T1's 5.7 ms estimate was withdrawn (proxy inconsistency). T2 is a large, risky rewrite of the decode
  graph for ~1%; not worth it now. Reopen only with a per-boundary timing method showing ≥4 ms/cycle.
