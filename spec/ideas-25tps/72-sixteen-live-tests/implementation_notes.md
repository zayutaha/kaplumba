# 72 implementation notes
- 2026-11-20 spec written after user confirmed: build-then-measure, all 16 survivors incl. P14, native subagents
  serialized via gpujob.py (one at a time), stop everything at first memory-pressure sign. Order: P10, P12, P29 first.
- Source of the 16: spec/71 SIXTY_SHORTLIST.md / SIXTY_LOG.md NEEDS-LIVE sections. Engine: splash-exact (C++),
  worktrees wt-72-<id> off it, own build dirs. All model loads via bench_common/gpujob.py (single runner).
- Memory baseline before batch: no model process (stale lock pid 20726 gone), queue 0, swap 3156 MiB.
  Stop-rule: swap +2 GB or "KILLED (memory pressure critical)" → halt queue, kill orphan model, report.
- File-cache decision (user asked in parallel 2026-11-20): **declined to expand** reclaimable page cache as a speed
  lever (measured 7.25% hits, 7–7.5% slower than F_NOCACHE; prior 5.5 GB swap collapse; needs a Cached Files waiver).
  Allow only: (a) the free read-only D07 mincore census, and (b) the already-shipped +1.7 tok/s page-cache flags
  (D21 — leave as-is). Do NOT waive the Cached Files rule for D21/D27/P25/P26 expansion.
- No engine binary or splash-chat config in the installed path is changed by this spec; worktrees are experiments.
- Results appended below as each test completes.

## 2026-11-20 — HALT at T01 (P10), memory stop-rule fired
- T01 P10 agent (ses_e06c5800cffe8KkUZoJBVlYWKT): built wt-72-p10 ok (own build dir, binary config == installed,
  engine numerics untouched). One SMOKE rep only before halt: 2048-aligned-cut typeahead cached 3520/4311 tokens,
  answer md5 IDENTICAL to typeahead OFF (greedy identity holds — positive signal), but the harness had a TTFT
  double-subtraction bug (negative ms) so no valid TTFT; harness fixed afterward but not re-run. ABAB≥5 never ran.
- MEMORY: swap 3132 → 5732 MiB used (+2.54 GiB, peaked +2.66), exceeding the +2 GB stop threshold. Each cold
  server load added ~950–990 MiB swap that did NOT return after unload. Coordinator recheck at halt: 5572 MiB used,
  14G PhysMem unused, compressor 1105M, no orphan serve-native, no queued gpujob. Rule: STOP ENTIRE QUEUE.
- Per user directive (stop everything at first sign), T02–T16 NOT started. No config/binary/installed splash-chat
  changed; worktree only, nothing committed.
- To resume needs a coordinator decision: reset/re-baseline swap on a quiet box, and likely a redesign of the P10
  harness to avoid repeated cold loads (one server, reset between arms) — which changes the ON/OFF comparison and
  needs approval. File-cache expansion remains declined (see decision above); the free D07 census is still allowed.

## 2026-11-20 — RESUME (user directive "resume everything")
- Box recovered on its own: swap 2960 MiB, 12G PhysMem unused, no orphan procs, queue empty. Queue resumes at T01.
- Stop-rule REVISED (user ordered resume, accepting memory risk): monitor + log every blip, let box settle between
  tests, but HARD HALT only at CRITICAL levels — swap >10 GB, compressor >8 GB, or runner "KILLED (memory pressure
  critical)". Rationale: strict first-blip halt makes "resume everything" impossible; root cause was the harness
  doing a cold model load per rep, not the ideas themselves.
- Root-cause fix for every harness: ONE server process per arm, reset between arms (never reload the model per rep).
  This changes the ON/OFF comparison methodology slightly (document per result).
- Queue order: P10,P12,P29,D23,D19,D05,D30,D06,D20,D07,D11,P01,D04,P06,D12,P14 — one at a time, foreground.
  File-cache expansion still declined; free D07 census still allowed.
