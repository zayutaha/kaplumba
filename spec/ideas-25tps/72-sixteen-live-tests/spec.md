# 72 — Run the 16 surviving idea live tests, one at a time

## Goal
Build the minimal probe/flag for each of the 16 SURVIVES-NEEDS-LIVE ideas from spec 71, then run its live
kill/A-B test to get a real number (or a real KILL). Start with P10, P12, P29. Each test runs in its own
worktree; all model loads serialize through `bench_common/gpujob.py`. Record a verdict per idea with measured
numbers, spread, and the memory footprint/swap evidence.

## Restrictions (standing + user 2026-11-20)
- **One model process at a time**, always, via `gpujob.py` (the engine lock is the sole serialization; treat
  exit 75 as busy, retry later). Never wrap in `scripts/gpuq`; never load directly from a worker outside the runner.
- **Stop everything at the first sign of memory pressure** (user directive 2026-11-20): if swap grows >2 GB from
  the ~3.1 GB baseline, or compressor spikes, or the runner logs "KILLED (memory pressure critical)", halt the
  queue, kill any orphan model process, and report before resuming. No new/external hardware, ever.
- A/B interleave (ABAB), report medians + spread; a gain inside spread is NOT a result.
- No KV quantisation, no quality loss, no memory-footprint increase in shipped config (except I1/D23 which is
  approved for measurement only — never wire default). Exact ideas must pass greedy-identical (and sabotage per
  AGENTS §3) before any coverage claim. Waiver ideas need user approval before default-on.
- Python only for offline analysis/harness; engine code is C++/ObjC++/Metal.

## Requirements
- R1 16 tests in this queue order: **P10, P12, P29**, then D23, D19, D05, D30, D06, D20, D07, D11, P01, D04,
  P06, D12, P14. One at a time (one agent in the foreground per test), P10 first.
- R2 Each agent works in its own worktree `~/.kaplumba/dev/wt-72-<id>` off `splash-exact`, own build dir; builds
  a minimal flag-gated probe where needed; runs its NEEDS-LIVE settling command from SIXTY_LOG.md.
- R3 Each result: verdict KEEP/KILL with measured number(s), ABAB table (median + spread), phys_footprint via
  `/usr/bin/time -l`, swap/wired/cached deltas, greedy-identical + sabotage for EXACT ideas.
- R4 Memory checked before/after every gpujob run; stop-rule enforced by coordinator between tests.
- R5 Findings appended to this spec's `implementation_notes.md`; task status to `tasks.md`.

## Acceptance criteria
- A1 Every one of the 16 has a written verdict backed by a measurement or a documented blocker (e.g. P14 sudo).
- A2 P10/P12/P29 completed first; no two model loads overlapped; zero swap-growth violations (stop-rule honored).
- A3 No shipped config/binary changed; memory stayed within gate; no coverage claim without sabotage.

## Open questions
- None. Scope (16 incl. P14), order (P10/P12/P29 first), build-then-measure, native-subagents-serialized, and the
  memory stop-rule were all confirmed by the user 2026-11-20. The file-cache waiver decision (declined to expand;
  allow only the free D07 mincore census) is recorded in implementation_notes.
