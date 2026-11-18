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
- [x] T5 DONE (splash-chat, agy side, outside repo: 0.1 s readiness poll; backup ~/.kaplumba/bin/splash-chat.bak-20261118; verified by T9 E2E) (agy, splash-chat side; Codex must not edit splash-chat) Readiness poll interval 2 s -> 100 ms in
  ~/.kaplumba/bin/splash-chat, if T4 confirms the poll quantisation.
- [~] T6 rerun (t6b) STOPPED at sampling check: OFF full-length paste5k nondeterministic under greedy (separate engine bug); verification passed (ON ready 9,053 vs OFF 16,089 ms). Earlier: (ON arm had no flags: gpujob drops caller env; rerun needed, see t6-combined-gate.md) Combined gate for SPLASH_WARMUP_ALLOC_ONLY=1 (T3 variant a, preferred: no background GPU work) +
  SPLASH_SKIP_COMPOSITE_WARMUP=1 (T2); this replaces T4. Each run starts a fresh server. Flags off vs both on:
  (1) identity: the standard 6 prompts (short, chat4 with turns 2-4 hitting the cached-state restore path, mid,
  paste5k, paste8k, followup) at their normal generation lengths, md5 must equal flag-off, x3;
  (2) launch->first token ABAB x3;
  (3) paste5k and paste8k as the FIRST request after launch, TTFT ABAB x3 (the arena growth cost now lands here);
  (4) follow-up TTFT for turns 2-3 x3;
  (5) phys_footprint peak median of 3 per arm, not higher.
  Also try variant (b) on (3) only if (a) makes paste TTFT slower beyond the spread. STOP and report.
- [~] T6c STOPPED at OFF identity check: paste5k e1600d... vs spec 58 reference 47452f... (hash convention or real mismatch, unresolved). ON identity, timing, footprint and Part 3 variants NOT RUN. See t6c-combined-gate.md.
- [x] T6d (split identity/timing, spec 58 ident.py with flags as K=V): identity PASS (OFF = deaa890 refs; ON x3 = OFF on all 6 prompts). Launch->first token 17,625 -> 10,951 ms (PASS). Follow-up turns 2-3 PASS (not slower). Footprint PASS (ON medians <= OFF). First-request paste TTFT FAIL: paste5k 11,968 -> 12,141 ms, paste8k 21,027 -> 21,928 ms (ranges do not overlap). Combined flags NOT default-safe until paste TTFT regression is explained. See t6d-combined-gate.md.
- [x] T7 (worktree commit 8d0524c) Remove the first-paste penalty of SPLASH_WARMUP_ALLOC_ONLY (T6d, 24ae3065): with the flag on, the first paste
  after launch is slower (paste5k +0.17 s, paste8k +0.90 s, ranges don't overlap). (1) Trace the first paste8k ON vs OFF
  by phase: arena/pool growth, scratch first-touch page faults (T3 saw ~75,600 minor faults during the warmup),
  pipeline creation, expert slot fill, KV runway. (2) Try at most 2 fixes in alloc-only mode: (a) pre-touch (fault in)
  the scratch/arena buffers the warmup used to touch, at allocation time, or in a background thread right after
  ready; (b) the cause-specific fix that (1) points at. Gates: first-request paste5k/8k TTFT ON ≤ OFF (ABAB x3),
  launch->first token still ≤ 12 s, identity via ident.py (6 prompts) = refs, footprint median not higher. STOP.
- T7 result: pre-touch fix FAILED (paste5k +398 ms, paste8k +877 ms vs OFF; launch/identity/footprint passed). Trace shows +466 ms GPU prefill compute on paste8k (Codex attribution; not fully explained). No second fix kept. ALLOC_ONLY stays default-off. See t7-first-paste.md.
- T7 note (coordinator): measured by the user's metric (launch -> first answer), alloc-only + composite-skip is faster in
  every case, even when the first message is a big paste: paste8k-first session OFF ≈ 16.1 + 21.0 = 37.1 s, ON ≈ 9.0 +
  21.9 = 30.9 s. The remaining penalty is +0.2-0.9 s on the first paste only.
- [~] T8 BLOCKED at verification: OFF already warms up with 2048 rows (Model.hpp:595 prefillTokenBudget=2048; Bootstrap.mm:221), so ONECHUNK is not distinct. Trade table not measured. See t8-one-chunk.md. One variant to recover the first-paste penalty: replace the max-size warmup with a single 2048-row (one chunk)
  warmup prefill (SPLASH_WARMUP_ONE_CHUNK=1), so every prefill kernel and its GPU mappings/expert slots are touched at
  full chunk size for ~1/4 of the cost. Gates as in T7 plus launch->first token. Report the trade table: launch->first
  token, first paste5k/8k TTFT, and paste-first session totals for OFF / alloc-only / one-chunk. STOP.
- User approved (2026-11-18): switch faster start-up on in splash-chat (accepting the first-big-paste +0.2-0.9 s).
- [x] T9 DONE (engine commit 26d83e81; install into bin/stack with backup stack.bak-20261118; E2E t9-e2e.md: launch->first token median 10,520 ms (10,424/10,520/11,417), warmup trace confirmed, short md5 6da90862 = fixed-verify ON ref) engine side PASS (build 8d0524c; identity x2 ON = refs; flags verified). Installed into bin/stack (backup stack.bak-20261118). Pending: agy splash-chat edit + end-to-end check. Install: build agent/load-62 HEAD (681fb7b + deaa890 GPU lock + spec 62 flags; trace code default off) as a
  clean release build; identity via ident.py, 6 prompts x2 with both flags ON, against the deaa890 refs. Back up
  ~/.kaplumba/bin/stack/ to stack.bak-20261118, then copy splash + splash.metallib + host-step.metallib in. splash-chat
  side (agy only): add SPLASH_WARMUP_ALLOC_ONLY=1 and SPLASH_SKIP_COMPOSITE_WARMUP=1 to ENGINE_ENV, plus the T5 0.1 s
  readiness poll. Then an end-to-end check through the installed splash-chat start path: launch->first token x3, and
  the first answer's md5 equal to the ident.py ON run. Rollback = restore both backups.
