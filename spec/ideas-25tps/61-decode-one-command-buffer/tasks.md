# Tasks
- [x] T1 Feasibility map + event-wait microbenchmark (Codex). DONE: NO-GO for T2 as sketched.
  Map: 7 NEEDS CHANGE, 0 MOVABLE, 0 BLOCKED. Blocker: CPU-written buffers consumed after an in-buffer event wait may
  read stale GPU cache lines (runtime/metal/MetalBackend.mm:1228-1234, 1273-1279). Microbench V1 median idle 125.25 us
  per boundary (MEASURED); V2 3.38 us is an aggregate proxy, not a per-boundary median (per-boundary timestamps
  unsupported on M4 Pro). Derived saving 5.73 ms/cycle, unproven. Details: feasibility.md; source commit 215d669 on
  agent/decode-61 (worktree); evidence/t1/.
- [ ] T2 Prototype + gates (Codex), only on GO. Not started (T1 is NO-GO).
