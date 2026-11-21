# C1 — trace-driven cache simulator for PHYSICAL SSD bytes (c1-a)

Math mode. All numbers MEASURED (from the 600 MB trace / saved result.json on disk) or
DERIVED (arithmetic in `csim.py`). No model, no build, no engine run.

## Scripts / outputs (all under `work/c1/c1-a/`)

- `csim.py` — single-file streaming simulator (one pass over 3,302,026 JSONL lines,
  ~62 s wall, peak RAM well under 1.5 GB; 632,403 reads held in memory).
- `result.json` — full machine-readable output (calibration scan, all probe metrics, ledgers).
- `sab_c0.json`, `sab_shuffle.json` — the two sabotage outputs saved separately.

Run:
```
python3 work/c1/c1-a/csim.py evidence/p0/trace.slots.jsonl --out work/c1/c1-a/result.json
```

## 1. Reconstruction (what the trace allows)

- **Slots/pools**: 7 pools from `pool_init` (slots 368/320/394/320/320/320/320; total 2362 = 4738 MiB —
  matches `--expert-memory 4950M`). Experts are **per-block**: ids 0..511 within each of the 48 blocks
  → 48×512 = 24,576 experts, matching `status_idle` `streamed_experts.experts=24576`. Each expert has
  3 projections (gate/up/down), so a page-cache region key is `(block, expert, projection, piece_from)`.
  Projection sizes (MEASURED, `expert_count=1`): p0 ≈ 614 KB, p1 ≈ 614 KB, p2 ≈ 870 KB → ≈ 2.1 MB/expert
  → 24,576 × 2.1 MB ≈ 51.6 GB ≈ `experts.bin` 51.15 GB (FACTS.md:167).
- **Decode cycles**: 48-block passes from `route_begin` (phase=decode), block wrap / request change starts
  a new pass. 366 complete cycles with the ssd_split window rule — exactly `evidence/p0/split.txt`.
  All trace `cycle`/`request` fields are 0, so the wrap is the only cycle clock.
- **Demand sets**: per route, demanded experts = `route_hit` ∪ `route_miss` experts (both carry block+expert).
  This is the only way to get hits, since a hit generates no read. `route_end.demand_count` is a per-route
  cross-check. Decode totals: 166,080 hits + 158,178 misses = 324,258 decisions (51.2% hit).
- **Reads**: `read_start`/`read_finish` matched FIFO by
  `(block,pool,expert_first,expert_count,projection,piece_from)` — 632,403/632,403 matched, 0 unmatched
  (same method as `bench/ssd_split.py:24-27`). Rate = bytes/(finish−start); the p10/p50/p90 are
  0.42 / 0.73 / 12.96 GB/s, so >6 GB/s cleanly separates page-cache copies from SSD reads.
- **Speculative set**: `read_ahead_plan`/`read_ahead_start` plus the `speculative` flag on reads.
  Speculative share = **0.5020 by read count** (317,457/632,403), matching FACTS.md:157 / split.txt.
  Within decode cycles only it is 0.5829 by count (57.4% by bytes) — prefill reads are demand-heavy,
  so the trace-wide 50.2% is the right calibration target.
- **Page-cache flags (source)**: shipped `~/.kaplumba/bin/splash-chat:35` sets
  `SPLASH_EXPERT_READ_CACHE=1`; `wt-59-t4i/runtime/model/ExpertStore.cpp:392-395` then makes
  `cacheable = !speculative || expertReadsCacheable()` → **all reads cacheable** at baseline.
  Replacement is `SPLASH_EXPERT_CACHE_POLICY=lrfu` (`splash-chat:32`), documented in
  `wt-59-t4i/runtime/model/SlotRecycler.hpp:31-44` (decayed per-key frequency, not LRU).

## 2. Model

- **Page cache**: byte-capacity LRU over region keys; every non-F_NOCACHE read inserts its region
  (evicting LRU until total ≤ C) and is "fast" iff all its regions are already resident.
  Hooks implemented exactly as requested: `victim(pool,candidates,state)`,
  `admit_pagecache(read,state)`, `prefetch_filter(plan,state)`.
- **Arena**: per-pool slot caches replayed from `slot_claim`/`lease_*`/`route_hit` events for the probes.
  Validation against the trace's own evictions: an LRU victim rule agrees with the shipped LRFU
  `slot_claim` victim on only **3.6%** of 181,194 evictions (a decayed-frequency approximation reaches
  12.6%). **Consequence: arena-replacement probe numbers are illustrative bounds, not calibrated
  predictions** — the baseline itself uses the trace's actual hits/misses, so it is unaffected.

## 3. Calibration (fit C and nothing else)

Fitted **C = 2.50 GB** (scan 0.5–24 GB, then 0.05 GB refinement; error = mean relative error on
physical MB/cycle and page-cache byte share). Each target MEASURED from `evidence/p0/split.txt`
and `duty.json` (FACTS.md:159-162):

| Target | Measured | Simulated @ C=2.5 GB | Error |
|---|---|---|---|
| Physical MB/cycle | 742.1 | 739.5 | −0.35% |
| Page-cache-served byte share (`rate>6`) | 0.268 | 0.2702 | +0.8% |
| Demand misses/cycle (trace `route_miss`) | 432.18 | 432.18 (trace-fixed) | 0% |
| Speculative share of reads | 0.502 | 0.5020 (trace-fixed) | 0% |

All four within 3%. Scan evidence: C=2.0 GB → 786.5 MB/0.227; C=2.5 → 739.5/0.270; C=3.0 → 701.1/0.306
(the calibrated `fast_share_all` column is in `result.json:calibration_scan`; C=2.0 gives share 0.227, C=3.0 gives 0.306).

**Cached Files comparison**: `evidence/p0/BASE_1/result.json` `sysm[].file_backed_bytes` mean =
**4.78 GB** (range 4.36–5.12, n=76; TRACE_1 = 4.46 GB). The fitted effective LRU capacity for
experts.bin regions is **2.5 GB ≈ 52%** of total Cached Files. Interpretation: Cached Files also holds
other file-backed pages (model/weight mappings, metadata) and/or the OS does not give all of it to the
expert working set. The simulator is calibrated on *behaviour*, so the 2.5 GB is the number to use for
predictions; the 4.78 GB is an upper bound on what could exist, not the effective capacity.

## 4. Sabotage (both saved to disk)

| Sabotage | phys MB/cycle | fast share | Expected | Observed |
|---|---|---|---|---|
| baseline (C=2.5) | 739.5 | 0.270 | — | — |
| (a) C = 0 | 1031.5 | 0.000 | page-cache share → 0, physical rises by the cached bytes | PASS |
| (b) shuffle expert ids within block (fresh random id per read) | 964.3 | 0.065 | hit rates collapse | PASS |

Note on (b): a single *consistent* permutation within each block preserves reuse and does **not**
break the cache (tested: phys stayed ≈751 MB). The meaningful sabotage must destroy the identity→region
association, so each read gets a fresh random id from its block. This is documented in `csim.py`.

## 5. Probes (physical MB/cycle, change vs 739.5 baseline)

| Probe | phys MB/cycle | Δ vs base | DERIVED tok/s (idle kept) |
|---|---|---|---|
| Baseline | 739.5 | — | 12.19 |
| P-excl (arena reads F_NOCACHE, page cache holds only non-arena experts) | 844.0 | **+14.1% (worse)** | 10.85 |
| P-resbias (arena victim prefers page-cache-resident experts) | 677.7 | −8.4% (rough bound) | 13.15 |
| P-noprefetch-unused (oracle: drop speculative reads evicted before first use; 19,865 reads) | 742.7 | **+0.4% (no gain)** | 12.15 |
| Belady arena bound, page cache on | 598.9 | −19.0% | 14.62 |

Detail:
- **P-excl is strongly negative.** The arena-resident set was reconstructed time-variantly from
  `slot_claim` add/evict events. Arena and page cache are *complementary*, not duplicate: 66% of
  speculative reads are themselves page-cache hits, and arena experts are exactly the hot ones whose
  re-reads the page cache serves. F_NOCACHE on them removes those hits → +14% physical bytes.
- **P-noprefetch-unused has essentially zero gain.** Physically, 349 MB/cycle of demand + 391 MB/cycle
  of speculative reads; dropping the 6% of speculative reads that are evicted-before-use also removes
  their page-cache insertions, so demand reads that relied on them become physical. Net +0.4%. This
  contradicts the frame's "−12.4% bytes from unused prefetch" assumption (FACTS.md:141) — on the
  calibrated page-cache model that saving does not materialise.
- **Belady / resbias** are arena-replay bounds (misses 94,433 vs 158,178 trace, ratio 0.597). Because
  LRU/LRFU victim agreement is only 3.6%, treat these as upper bounds on replacement gain, consistent
  with the dead list (spec 67: "replacement alone ≤1%", "Belady 87–88% vs LRFU 80.5%").

## 6. DERIVED tok/s — P0 ledger

`busy_ms = physical_MB / 4.25 GB/s` (FACTS.md:160); `cycle_ms = busy_ms + 25.3 ms` idle
(FACTS.md:161-162); `tok/s = τ × 1000 / cycle_ms`, with **τ = 2.4295** calibrated so the baseline
reproduces today's **12.19 tok/s** at 199.3 ms/cycle (FACTS spec.md:6). Busy ms uses 4.25, *not* 6.69:
the SSD-corrected ceiling is 4.5–4.8 GB/s (FACTS.md:173-182), so R has ≤12% headroom.

```
baseline         busy 174.0  + idle 25.3 = cycle 199.3 ms → 12.19 tok/s  (×1.00)
C=0 sabotage     busy 242.7  + idle 25.3 = cycle 268.0 ms →  9.07 tok/s  (×0.74)
P-excl           busy 198.6  + idle 25.3 = cycle 223.9 ms → 10.85 tok/s  (×0.89)
P-noprefetch     busy 174.7  + idle 25.3 = cycle 200.0 ms → 12.15 tok/s  (×1.00)
Belady bound     busy 140.9  + idle 25.3 = cycle 166.2 ms → 14.62 tok/s  (×1.20)
```

If the 25.3 ms idle were fully filled, baseline would be `1000×2.4295/174.0 = 13.96 tok/s`;
Belady+filled = `1000×2.4295/140.9 = 17.24 tok/s`. Neither reaches 24.4.

**Bottom line for the coordinator**: the target needs ≈−43% physical bytes plus idle filling
(FACTS.md:183-185). The strongest exact bound on this trace is Belady arena replacement at −19% bytes
(14.6 tok/s) — still far short. Page-cache exclusivity and unused-prefetch dropping are **kills** on this
calibrated simulator (the latter directly contradicts the frame's −12.4% assumption). No cache-policy
route here is an exact path to 24.4 tok/s; the R (SSD rate) family remains capped at ~+6–12%.

## 7. Sources / dead-list check / constraints

- Numbers: `evidence/p0/split.txt` (f_trace 0.268, 742.1 MB/cycle, 4.25 GB/s, 25.3 ms idle),
  `evidence/p0/duty.json` (432.9 misses/cycle), `evidence/p0/BASE_1/result.json` (4.78 GB Cached Files),
  `wt-59-t4i/runtime/model/ExpertStore.cpp:392-395,1873-1885` and `SlotRecycler.hpp:31-44`,
  `~/.kaplumba/bin/splash-chat:32-35`, `FACTS.md:151-185`.
- Dead list checked (WORKER-RULES §7): `ideas-25tps/README.md`, `67-decode-2x/spec.md` (prefetch/prediction
  flat, replacement ≤1%), `70-…/SIXTY_SHORTLIST.md`, `72-sixteen-live-tests/tasks.md` (D30 hit +5 pt/tok/s flat;
  D23 lend +0.39), `FACTS.md:111-122` §Dead. This task is a **measurement/calibration** deliverable, not a new
  idea; its results *reinforce* the existing prefetch/replacement kills with a calibrated byte-level model.
- Exactness/memory: changes nothing in the engine; no model load, no hardware, no new memory. All hooks are
  functions only, ready for later helpers.
