# Tasks
- [x] T1 (commit 1849e2d in agent/load-62) Load ledger (trace behind SPLASH_LOAD_TRACE=1), warm x3 + cold if reproducible; ranked idea list. STOP.
- [x] T2 (worktree commit c57640e; coordinator 9b9af6cd) Break down the two unexplained phases from T1 (ledger.md): "Warmups" 8,856 ms (47% of launch->first token) and
  "process exec + launch remainder" 2,470 ms (derived, not timed). For each warmup sub-step: what it does (path:line),
  its time, and what depends on it (first-prefill speed? exactness? decode?). For each one that can be skipped,
  deferred until after the first token, overlapped with weight reads, or run in parallel: measure launch->first token
  and first-answer md5 with it changed (ABAB x3 warm, existing env flag or a new default-off one). Time the exec
  remainder directly (splash-chat start, server spawn, venv/interpreter start, port wait/poll interval). No
  optimisation kept yet; STOP and report a ranked list with MEASURED savings.
