# Tasks
- [x] T1 (commit 1849e2d in agent/load-62) Load ledger (trace behind SPLASH_LOAD_TRACE=1), warm x3 + cold if reproducible; ranked idea list. STOP.
- [x] T2 (worktree commit c57640e; coordinator 9b9af6cd) Break down the two unexplained phases from T1 (ledger.md): "Warmups" 8,856 ms (47% of launch->first token) and
  "process exec + launch remainder" 2,470 ms (derived, not timed). For each warmup sub-step: what it does (path:line),
  its time, and what depends on it (first-prefill speed? exactness? decode?). For each one that can be skipped,
  deferred until after the first token, overlapped with weight reads, or run in parallel: measure launch->first token
  and first-answer md5 with it changed (ABAB x3 warm, existing env flag or a new default-off one). Time the exec
  remainder directly (splash-chat start, server spawn, venv/interpreter start, port wait/poll interval). No
  optimisation kept yet; STOP and report a ranked list with MEASURED savings.
- [x] T3 (worktree commit 464bbee; both variants default-off; see t3-max-prefill.md for caveats) "Maximum prefill" warmup (6.5 s, T2): break it down. Time its sub-parts: buffer/arena allocation and growth,
  Metal pipeline creation, page-in of weights/experts, and the GPU compute itself. Say what the first answer actually
  needs from it. Try at most 2 variants behind default-off flags:
  (a) allocate the same buffers directly without running the dummy prefill;
  (b) run the warmup after the server reports ready / after the first token, in the background, with requests waiting
  on it only if they need it.
  Gates per variant: first-answer md5 and paste5k/paste8k md5 match flag-off; launch->first token ABAB x3; paste5k TTFT
  not slower (x2); peak phys_footprint not higher. STOP and report.
- [ ] T4 Composite-skip check (SPLASH_SKIP_COMPOSITE_WARMUP=1 from T2): follow-up TTFT for turns 2-3 (cached-state
  restore path) ON vs OFF x3, md5s, footprint. Explain the extra ~1.3 s (launcher 2 s readiness poll?). STOP.
- [ ] T5 (agy, splash-chat side; Codex must not edit splash-chat) Readiness poll interval 2 s -> 100 ms in
  ~/.kaplumba/bin/splash-chat, if T4 confirms the poll quantisation.
