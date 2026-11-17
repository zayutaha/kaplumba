# Tasks
- [x] T1 Feasibility map + event-wait microbenchmark (Codex). DONE: NO-GO for T2 as sketched.
  Map: 7 NEEDS CHANGE, 0 MOVABLE, 0 BLOCKED. Blocker: CPU-written buffers consumed after an in-buffer event wait may
  read stale GPU cache lines (runtime/metal/MetalBackend.mm:1228-1234, 1273-1279). Microbench V1 median idle 125.25 us
  per boundary (MEASURED); V2 3.38 us is an aggregate proxy, not a per-boundary median (per-boundary timestamps
  unsupported on M4 Pro). Derived saving 5.73 ms/cycle, unproven. Details: feasibility.md; source commit 215d669 on
  agent/decode-61 (worktree); evidence/t1/.
- [ ] T2 Prototype + gates (Codex), only on GO. Not started (T1 is NO-GO).
- [ ] T1b Visibility stress test (decides GO): in one command buffer, at each of 48 boundaries the CPU writes fresh
  random data (sizes/patterns like expert slot tables, source offsets, indirect grid, KV locations, staged embeddings;
  shared storage, plus the variant where the GPU also read the same lines earlier in the CB) then signals the event; the
  GPU waits and checksums what it reads. ≥100,000 boundaries; also test with explicit cache-flush options
  (e.g. memory barriers / didModifyRange equivalents / separate encoders). Zero stale reads in the fastest correct
  variant = GO; report its idle per boundary. Sabotage: skip the CPU write -> checksum fails.
