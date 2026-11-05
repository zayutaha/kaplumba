# Tasks

Ordered, small, independently verifiable. Update status and commit hash
immediately after each. A task is done only when its test has been seen to fail
first where applicable (AGENTS.md §3.4).

## P0 — Decide

- [ ] **T0 Registry freeze.** Files: `spec.md`, `plan.md`, `tasks.md`,
      `ideas.md`, `theories.md`. Intent: record the catalogue and the five
      verified theories before any experiment can bias them. Test: none
      (documentation); review for a prediction on every idea.
- [x] **T1 Oracle-pinning control.** Files: isolated Splash worktree,
      `runtime/model/ExpertStore.cpp` (diagnostic flag only). Intent: admit the
      next block's exact routed set one block early so exposed wait is near
      zero. Test: 128-token run; report wall, host-step, exposed gap, demand
      bytes vs baseline. **This answer gates P1–P4.**
      **Status 2026-11-05:** exact pinning is not buildable (52.8 GB); answered
      by a five-request repetition proxy instead
      (`evidence/t1-oracle-proxy-20261105/`). Prose 9.6–10.0 tok/s at
      226.5 MB/token; repetition 49.9–56.4 tok/s at 30.4–38.1 MB/token. Cycle
      time is demand bytes at 1.7–2.6 GB/s, so the wall is bytes, not compute,
      and the compute ceiling is ≥56 tok/s. Prose clairvoyant bound is
      **19.1 tok/s**, so P1–P4 cannot reach 42 on prose. Commit `05727d91`.

- [ ] **T2 Exposure attribution.** Files: same worktree, counters only. Intent:
      correlate `exposedGapNanoseconds` and host-step time per block against
      wall and GPU span. Test: sabotage by forcing a cold miss; the counter must
      move. Record ms/token of exposed read wait.
      **Status 2026-11-05:** answered indirectly, counter still invalid. The
      target-only control prices width-1 at 54.9 ms/token and width-8 dflash at
      17.3–19.9 ms/token, while prose dflash is 113.5 ms/token; the difference
      is read wait, not compute. `exposedGapNanoseconds` still reads 0/invalid,
      so the direct sabotage test remains open.

## P0b — Make replay trustworthy

- [ ] **T3 Replay audit.** Files: replay tool under
      `spec/splash-shared-expert-cache-efficiency/evidence/.../route_context_lab.cpp`
      (copy, do not edit evidence). Intent: charge real slot bytes, leases,
      scan marking, plan mask. Test: reproduce the live hit rate on the same
      trace within 2 pt, or document the residual and its cause.
- [ ] **T4 Prefill/scan reproduction.** Files: replay tool. Intent: include
      prefill events and ARC/LRU scan differences. Test: hit rate after prefill
      matches live within 2 pt; otherwise record the gap.

## P1 — Cheap wins (each: replay, then one interleaved live pair)

- [ ] **T5 Scan-protected LRU (R2).** Files: `ExpertCachePolicy.hpp`,
      `SlotRecycler.*`, `dev/tests/engine/`. Test: pure-helper unit tests for
      scan marking; sabotage removes the marking and the test fails; live pair
      at equal arena bytes.
- [ ] **T6 LRU vs ARC at equal bytes (R1).** Files: env flag only. Test:
      interleaved A/B, three pairs, medians and minima vs noise envelope.
- [ ] **T7 Bytes-per-hit eviction (R5).** Files: `SlotRecycler.*`. Test:
      replay with per-layout bytes; unit test that a 2.66 MB victim is preferred
      over a 1.51 MB victim at equal hit count.
- [ ] **T8 Precision gate (S8).** Files: `ColdScorePredictor.*`,
      `ExpertStore.cpp`. Test: from score capture, net bytes at thresholds;
      live check that gated-off calls issue zero speculative reads.
- [ ] **T9 Coalescing (S3).** Files: `ExpertReadSchedule.hpp`. Test: same bytes,
      fewer read operations; live A/B on effective GB/s.

## P2 — Bytes per token

- [ ] **T10 Variable-size arena prototype (C1).** Files: new
      `GlobalByteArena.hpp` + replay model. Intent: prove packing and lease
      safety offline before touching kernels. Test: replay reclaims the modeled
      bytes; property test that no leased slot is ever moved.
- [ ] **T11 Dedup measurement (C3).** Files: offline hashing tool over the
      checkpoint. Test: report duplicate byte fraction; if < 1%, reject.
- [ ] **T12 PLE/state reclaim (C4).** Files: `main.mm`, memory audit. Test:
      footprint drop with no throughput loss; guard stays active.

## P3 — Predictors (only against the H5 bar)

- [ ] **T13 Incremental-precision harness (H5).** Files: offline evaluator.
      Intent: score every predictor on nonresident, non-planned strict-miss
      bytes only. Test: feed the known resident-heavy set; the harness must
      report ~40% precision, not 64%.
- [ ] **T14 Net-bytes objective (P10).** Files: trainer (CPU only). Test:
      held-out incremental precision ≥ 50%; otherwise reject with numbers.

## P4 — Structural (separate specs required)

- [ ] **T15 Verify-width study (X1).** Files: kernel/verify spec. Test: tokens
      per target pass and bytes per emitted token; exactness gate.

## Closing

- [ ] **T16 Review against acceptance criteria.** Files: `spec.md`,
      `implementation_notes.md`. Test: every criterion has a receipt or an
      explicit "not run — blocked by X".
