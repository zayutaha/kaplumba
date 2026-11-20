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
