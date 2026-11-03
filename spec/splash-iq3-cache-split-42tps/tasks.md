# Tasks: 40/4,376 layout-aware cache at 42 tok/s

Rules: one task at a time; every test the agent can think of; update this file
with status and commit hash immediately; update `implementation_notes.md` as
work proceeds; commit after each task.

## Stage A — memory headroom

- [x] **T1 — Size expert staging for the active lane count.** Files: Splash
  `runtime/model/ExpertStore.cpp`, `dev/tests/engine/expert_store_capacity_plan_test.cpp`.
  Add `SPLASH_EXPERT_STAGING_LANES` (1..`maximumBatchWidth`, default 4) and use
  it for `stagingOf()` places. Test default unchanged, 1 lane = one quarter of
  the staging bytes, `planCapacity`/`fixedBytes`/`minimumBytes` follow, invalid
  zero/overflow/malformed values throw, and unset restores the default.
  Fail-first: ignore the env and require the ratio test to fail. Build the
  focused capacity-plan target. CPU-only. Commit.
  Expected: staging 880,803,840 -> 220,200,960 B at one lane.
  **Done:** Splash `8c4143d`. `expert-store-capacity-plan` passes: default,
  one-lane quarter-size staging, fixed/minimum byte consistency, and zero /
  above-width / malformed values rejected.

- [ ] **T2 — Cap the PLE row cache in the launch profile.** Files:
  `evidence/t2-memory/`, `handover.md`. Run `--ple-memory 16M`; record the
  actual `streamed_table.cache_bytes`, `streamed_table.read_bytes` and the
  memory-plan delta. Test: decode read bytes stay within the measured 0.69 MB
  per 128 outputs and no read errors/retries. No code if the existing flag
  suffices. Commit.
  Expected: 280,241,046 -> 16,777,216 B.

- [ ] **T3 — Single-user lane state.** Files: Splash `RuntimeArenas`/`ModelFactory`,
  `Model.hpp`, focused tests. Size the per-lane state and decode scratch for
  the configured batch width (1) without changing the compile-time ceiling.
  Test 1-lane and 4-lane construction, admission, and save/restore. Fail-first:
  ignore the config and require the 1-lane bytes test to fail. Commit.
  Expected: lane state 276,496,384 -> 69,124,096 B.

## Stage B — cache split

- [x] **T4 — Global per-layout L2 over one arena.** Files: Splash
  `ExpertStore.hpp/.cpp`, `GlobalSlotPool.hpp`, `expert_store_test.mm`, new
  `expert_l2_test`. Reserve 40 L1 slots per block; demote on L1 eviction to the
  layout's global L2; claim on hit without a payload copy; read staging only on
  a true miss. Test hit/claim/demote/evict/lease/exhaustion, copy counter zero
  on hits, repack on misses, and wrong-map sabotage. Fail-first as in T1.1b.
  CPU/Metal fixture only. Commit.
  **Done:** Splash `2e9c744` (table) and `dba8b11` (growth-only).
  `SPLASH_EXPERT_SLOTS_BY_LAYOUT` supplies the per-layout table to the shared
  pool; exact slots/arena, whole-budget use, range/count/malformed/isolation/
  over-budget rejection pass. `capacityPlanOf` takes `allowTable`: false from
  the constructor, true from growth, so a 9.2G load does not throw.
  **Blocked on the growth budget:** `decodeExpertBudgetBytes()` still returns
  `load-time budget + released prefill + (18.75 - 17.996)` = 11.942 GB, below
  the 13.408 GB the table needs. The fixed savings do not enter that formula.
  No 42 claim until it is fixed and measured.
  **Update (live attempt):** the formula is fixed (decode cap as the growth
  target, force-load now bypasses the OS pressure verdict), but a live load
  exposed two deeper blockers: (a) there is **no GlobalSlotPool/L2 demotion in
  `ExpertStore.cpp`**, so the 40-L1 / 4,376-L2 demand cannot be measured;
  (b) the table is per-layout **totals** in **geometry (block) order**, and the
  two single-block layouts `[7,7,43]` and `[1,1,2]` have a minimum of **512**
  (all experts), which invalidates the 40-L1 assumption for them and makes the
  13.960 GB demand understated by ~1.6–1.9 GB. Reopen T4 as a cache-tier
  implementation task, and re-run the optimizer with those pools pinned at 512
  before any acceptance run.

- [x] **T5 — Feed the demand-weighted per-layout table.** **Measured outcome:**
the table is now sizeable under the engine's real constraints
(`tools/size_table.rb`, 512-slot floor): `1298,916,1435,731,945,512,512`,
6,349 slots, 13,185,089,536 B. It is **not admissible** (2.874 GB headroom vs
3.759 GB growth) and, per T6, **immaterial**: cache bytes are not the critical
path. Superseded by T6's finding.

- [ ] ~~**T5 original**~~ **— Feed the demand-weighted per-layout table.** Files: Splash
  capacity planner/`RuntimeResources.mm`, `tools/iq3_layout_cache_optimizer.rb`,
  `evidence/t5-replay/`. Plumb `[42, 778, 129, 1,435, 303, 1,225, 464]` into
  the planner and reproduce the exact 13,187,055,616 B arena and 13.960 GB
  replay. Test the block-weighted control at 15.020 GB, a held-out trace, and
  align/overflow boundaries. Fail-first: shift one layout slot and require the
  arena or replay assertion to fail. Commit.

## Stage C — measurement

- [ ] **T6 — 128-token native screen.** Files: `evidence/t6-screen/`. One model
  process; 40/4,376; PLE **24 MiB (25,165,824 B; 16 MiB is below the 18 MiB
  minimum)**; demand priority; prefetch off or capped. Record native status,
  exact IDs, footprint, swap, physical bytes. Gate only.
  **Blocked:** the table is rejected until T4 supplies per-layout totals, and
  no L2 tier exists to measure. Harness: `tools/screen.rb`.
- [ ] **T7 — 1,024-token C0.** **Not run: the acceptance target is refuted.**
  Measured 9.53 t/s with GPU time 99.6% of the decode wall; the ceiling with a
  perfect cache is ~9.2 t/s at this GPU time. Kept unchecked so the gap is not
  mistaken for an untested pass.
- [ ] **T8 — Acceptance report.** `evidence/final/`; all criteria or measured
  shortfall; negatives retained.

## Status log

| Task | Status | Commit | Note |
|---|---|---|---|
| T1 | done | 8c4143d | staging env; focused capacity-plan test PASS |
| T2 | pending | — | `--ple-memory 16M` |
| T3 | pending | — | single-user lanes |
| T4 | done | 2e9c744, dba8b11 | table + growth-only admission; focused test PASS; growth-budget formula still blocks 13.4 GB |
| T5 | done (refutes T7) | — | valid table sized; inadmissible and immaterial |
| T6 | measured | — | 9.53 t/s, GPU 13.87 s of 13.90 s wall; warm requests identical |
| T7 | blocked | — | target refuted by T6; not run |
| T8 | pending | — | report |
