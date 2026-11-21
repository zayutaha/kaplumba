# R3b — joint oracle: arena AND page cache both optimal, today's capacities

Math mode. No model, no build, no engine run. Scripts + result under `work/r3/r3-b/`
(`joint_oracle.py`, copied unmodified `csim.py` + `oracle.py`, `result.json`).
One streaming pass over `evidence/p0/trace.slots.jsonl` (629 MB, 632,403 reads,
366 decode cycles), ~80 s, RAM < 1.5 GB.

## Verdict (DERIVED)

**Even with both tiers simultaneously at their Belady optimum at TODAY's effective
capacities, the P0 ledger gives 22.01 tok/s — SHORT of 24.4.** Page-cache-optimal
alone (451.1 MB/cycle) is 18.48; adding optimal arena replacement brings it to
361.7 MB/cycle (22.01 tok/s). The joint ceiling crosses 24.4 only if Cached Files
are grown to their full 4.78 GB (29.70 tok/s) — forbidden by spec.md:31-32 — or
if the 10.7 ms cycle-seam idle is also removed (24.37 tok/s at idle 14.6, i.e.
barely 24.4). Both extra levers are outside "policy at fixed memory":
capacity growth is banned and idle removal is a separate machinery lever, not a
cache-policy result.

This confirms R2d's reading: the oracle headroom is not realisable at fixed
memory. R3b is the *ceiling of the whole policy-at-fixed-memory family*, and that
ceiling (22.0 tok/s at idle 25.3) lies below target.

## Baseline reproduction (sanity, MEASURED → DERIVED)

| check | value | source |
|---|---|---|
| LRU page cache @ C=2.5 GB, physical MB/cycle | **739.5** | this run; = R2d `oracle_result.json lru25_sanity 739.528`, = c1 `result.json baseline.phys_mb 739.53`, = P0 target 742.1 (split.txt) within 0.4% |
| arena trace misses / hits | 158,178 / 166,080 | c1 `result.json arena`, reproduced exactly |
| Belady arena misses / hits | 94,433 / 229,825 | ratio 0.5970 = c1 `probes.belady 94433` |
| mean Cached Files total | 4.782 GB | R2d recompute from `BASE_1/result.json sysm[].file_backed_bytes` |
| arena assignment bytes | 4.969 GB (2362 slots; pools 368/320/394/320/320/320/320) | trace `pool_init`, c1 `result.json pools` |

Ledger convention (assignment §Methods): `busy_ms = phys_MB/4.25`, `cycle = busy + 25.3`,
`tok/s = τ·1000/cycle`, τ=2.4295 calibrated to reproduce 12.19 at 739.5 MB/cycle.
24.4 tok/s needs ≈315.7 MB/cycle at idle 25.3, or ≈361.1 MB/cycle if the 10.7 ms
seam idle is removed (DERIVED: cycle 99.57 ms).

## JOINT ORACLE — physical MB/cycle and tok/s (DERIVED)

Two-tier model: arena = Belady over experts at real per-pool slot caps; page cache =
Belady over region keys `(block,expert,projection,piece)` at capacity C. Physical =
(page-cache-physical demand bytes)×(arena miss ratio 0.5970) + page-cache-physical
speculative bytes. Speculative prefetches stay a fixed stream (they fill the arena);
this is the conservative choice. Generous "unified" bound below merges the tiers.

| config | phys MB/cycle | Δ vs 739.5 | busy ms | cycle ms | tok/s (P0 ledger) |
|---|---|---|---|---|---|
| Baseline (shipped) | 739.5 | — | 174.0 | 199.3 | **12.19** |
| Page cache Belady @2.5, arena shipped (matches R2d 451.1) | 451.1 | −39.0% | 106.1 | 131.4 | 18.48 |
| Arena Belady, page cache LRU @2.5 (matches c1-a 598.9) | 598.9 | −19.0% | 140.9 | 166.2 | 14.62 |
| **JOINT: both optimal @ C=2.5 GB (today, no growth)** | **361.7** | **−51.1%** | 85.1 | 110.4 | **22.01** |
| JOINT @ C=3.5 GB (sensitivity) | 299.5 | −59.5% | 70.5 | 95.8 | 25.37 |
| **JOINT @ C=4.78 GB (full Cached Files — FORBIDDEN)** | **240.1** | **−67.5%** | 56.5 | 81.8 | **29.70** |

Page-cache split at the joint @2.5 point: demand physical 222.0 MB/cycle,
speculative physical 229.2 MB/cycle (before arena scaling of demand). At C=4.78:
151.2 / 149.9 MB/cycle.

**Generous unified upper bound** (one Belady cache = arena bytes + C, perfect
exclusivity — strictly dominates the two-tier model, unattainable in the engine):

| unified capacity | phys MB/cycle | tok/s | note |
|---|---|---|---|
| 7.47 GB (arena 4.969 + C=2.5) | 207.4 | 32.79 | |
| 7.24 GB (arena assignment 4.74 + C=2.5) | 213.1 | 32.20 | **exactly R2d `C=7.24GB` 213.1 — cross-check PASS** |
| 9.75 GB (arena 4.969 + full Cached Files 4.78) | 149.9 | 40.11 | = R2d `C=9.75GB` 149.9 |

## Split of the gain between the tiers (DERIVED, C=2.5)

Total gain baseline → joint = 739.5 − 361.7 = **377.8 MB/cycle (−51.1%)**.
Order-dependent Shapley-style marginal contributions:

| decomposition | page-cache tier | arena tier |
|---|---|---|
| add page-cache optimality first | 288.4 (76.3%) | 89.4 (23.7%) |
| add arena optimality first | 237.2 (62.8%) | 140.6 (37.2%) |

**The page-cache tier carries 63–76% of the joint gain; the arena tier 24–37%.**
The two tiers overlap (an arena-resident expert's re-read is often a page-cache
hit — c1-a P-excl trap, +14% when made exclusive), so marginal numbers depend on
order, but the page cache is clearly the dominant half. Approximation: average
of the two orders → PC ≈ 69.6%, arena ≈ 30.4% of the gain.

## Idle sensitivity — where the joint ceiling actually crosses 24.4

Joint @2.5 phys = 361.7 MB/cycle → busy 85.1 ms:

| idle (ms/cycle) | cycle ms | tok/s | vs 24.4 |
|---|---|---|---|
| 25.3 (today, P0) | 110.4 | 22.01 | **below** |
| 14.6 (10.7 ms seam removed) | 99.7 | 24.37 | ≈ target, just short |
| 0 (full overlap) | 85.1 | 28.55 | above |

So at fixed capacity and today's idle the joint optimum fails; reaching 24.4
needs the seam-idle lever *on top of* a Belady both-tiers oracle (already
unrealisable) — two stacked idealisations.

## Mandatory sabotage rows (DERIVED; all break the claim in the right direction)

| sabotage (same script, broken assumption) | phys MB/cycle | expected | observed | ledger tok/s |
|---|---|---|---|---|
| anti-Belady page cache @2.5 (evict nearest next use) | **1031.5** | all bytes physical, worse than baseline | 1031.5 (= total read bytes) | 9.07 |
| worst arena (evict nearest next use) + PC-optimal @2.5 | **666.6** | arena assumption carries its gain | above the 361.7 joint, → 13.34 | 13.34 |
| **full inversion: worst arena AND anti-Belady PC @2.5** | **1457.7** | far worse than baseline | +97.1% vs 739.5 | 6.60 |

The full-inversion row (6.60 vs joint 22.01) proves the optimality assumptions in
this script are doing real work and are not a constant. The anti-Belady page-cache
row reproduces R2d's 1031.5 exactly (sanity against the copied oracle code).

## Caveats / why this is a ceiling, not a proposal

- **Both tiers' Belady is unrealisable at fixed memory.** Page-cache replacement
  is OS LRU (not steerable — R3c tests eviction), and arena replacement is
  shipped LRFU; LRU-victim agreement with the engine's slot_claim evictions is
  only 3.6% (c1-a.md:54-56). Live replacement gains are ≤1% (67-decode-2x/spec.md:20-23).
- C=4.78 GB means handing *all* existing Cached Files to experts (today the
  effective expert share is 2.5 GB ≈ 52%); spec.md:31-32 forbids growing/steering
  Cached Files as a hidden cache. It is reported only as the requested second row.
- The two-tier physical-byte formula (c1-a's demand-scaling heuristic) is an
  estimate of the joint optimum; the unified-Belady rows are the true relaxed
  ceiling and are even higher, so the verdict (fixed-capacity joint < 24.4) is
  robust to that modelling choice.
- τ held at 2.4295; the target is defined at this τ in the assignment. Raising τ
  is a separate dead-ish lever (dead list: verify-width sweep, FACTS:119).

## Constraints / dead-list / exactness

- Dead list checked (WORKER-RULES §7): `ideas-25tps/README.md` (item 17 LRU 75% /
  Belady 87.6% ceiling; replacement dead; "speculative admission isolation −3 to
  −13.5% DEAD"), `67-decode-2x/spec.md:20-23` (replacement ≤1%),
  `70…/SIXTY_SHORTLIST.md` (D07 arena/page-cache exclusive victim — killed: 7.25%
  hits, 7–7.5% slower), `72-sixteen-live-tests/tasks.md`, FACTS.md §Dead:111-122.
  This is an impossibility/ceiling measurement, not a new idea; it reinforces
  those kills quantitatively.
- Exactness: no engine change; oracle uses future knowledge (Belady), so it is an
  upper bound only — not an implementable exact policy. No output is touched.
- Memory: no growth in the primary row (C=2.5 = today's effective capacity,
  arena 2362 slots fixed). The 4.78 GB row is flagged as forbidden-to-implement.
- No new hardware, no model load, no build, no engine/benchmark run. Python only;
  single streaming pass, < 2 min, peak RAM < 1.5 GB.
