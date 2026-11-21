# W1 L06 — Arena packing efficiency — stance: physicist

**Verdict: 0 ideas survive.** The lens's premise (fixed-size slots padding the arena) is false in
the shipped engine: slots are already variable-size, one pool per expert format. The remaining
packing inefficiency is bounded at ≤1 hit-point ≈ +0.2 tok/s, and an offline byte-budget-constrained
reallocation on the saved trace found 0 gain (a naive byte-greedy allocation was 6.8% worse). This
lens cannot contribute materially to 12.19 → 24.4 tok/s.

## Bound derivation (the deliverable)

### 1. The arena already has variable-size slots — no fixed-slot padding to recover
- `arenaBytes(layout, slots) = Σ_{z=0..2} Σ_{plane=0..2} alignWeightOffset(slots * plane_bytes)` —
  `runtime/model/ExpertStore.cpp:514-519`. Each of the 3 projections (gate/up/down) has plane0,
  plane1 and meta planes; each plane is its own region sized `slots × plane_bytes`.
- At construction, each pool gets its **own** Metal buffer of `region` bytes, accumulated with the
  same layout-specific plane sizes — `ExpertStore.cpp:3881-3899`.
- `formats` in the shipped trace has 7 distinct *routed* layouts (gate/up, down), with whole-expert
  byte sizes (gate+up+down, using the piece table at `w0-F9-b.md:14` and format→name map at
  `w0-F5-a.md:34`): 1,510,400 / 1,715,200 / 1,868,800 / 1,971,200 / 2,176,000 / 2,329,600 /
  2,662,400 B. (MEASURED from `routes.jsonl` Counter over 28,416 records + DERIVED arithmetic.)
- So the headline "2.006 MiB/slot" is only `4,968,955,904 / 2362 = 2,103,368 B` — an **average**
  over pools (`BASE_1/result.json:691,693`), not a uniform slot padded to the largest format.
  There is no per-expert padding to remove.

### 2. Intra-pool alignment waste ≤ ~1.1 MB (0.023% of arena)
- `alignWeightOffset` rounds each region up to 16 KiB — `runtime/model/WeightLayout.hpp:16,22-24`.
- Upper bound: 16 KiB × 9 regions × ≤8 layout pools ≈ 1.1 MB (DERIVED). Even perfect packing
  recovers <0.03% of the 4.969 GB arena → <0.1% more slots.

### 3. Cross-pool fragmentation is worth ≤1 hit-point
- Shipped hit = 52.0% (`FACTS.md:14`); the single-pool LRU simulator at the same 2362 slots =
  53.0% (`FACTS.md:91`). The sim has no cross-pool partition; the engine does. The 1-point gap is
  an **upper bound** on all fragmentation/partition loss (and it is confounded by LRFU-vs-LRU
  policy differences, `FACTS.md:94`, so the true packing loss is likely smaller).
- Conversion to speed, DERIVED from FACTS: 409 routed/token (`FACTS.md:14`) → 1 hit-point saves
  4.09 misses/token × 2.405 MB/miss (`FACTS.md:70`) = **9.84 MB/token**. At the BASE-effective
  0.142 ms/MB (`FACTS.md:24`) that is **1.40 ms/token**: 81.85 → 80.45 ms → **12.43 tok/s**
  (+0.24 tok/s, +2.0%). Target needs +12.21 tok/s.
- Even the *whole* single-pool Belady gap (74.2% − 52.0% = 22.2 pt, `FACTS.md:91`) is a
  replacement-policy gain, not a packing gain; it is already ruled out in `FACTS.md:36-38`
  (Belady@2362 ≈ 19.7 tok/s ceiling).

### 4. Offline kill of the only real candidate (reallocating slots across format pools)
Ran an LRU sim on `69…/t3/oracle/routes.jsonl` (592 cycles × 48 blocks, 7 layout pools), keyed by
(request, cycle) and (block, expert), using all 88 selected routes per record (same definition as
`69/bench/analyze_routes.py:18-40,61-80`). Slot allocation constrained to the measured
`l1_bytes = 4,968,955,904` (`BASE_1/result.json:693`):

| allocation | miss-weighted bytes | vs baseline |
|---|---|---|
| shipped block-proportional (2362 slots) | baseline | 0% |
| greedy max hit/byte under same budget | worse | −6.8% |
| local 20-slot swaps keeping bytes fixed | no move improved | 0% |

The block-proportional split is already a local optimum; byte-greedy is worse because it starves
the high-occupancy formats. No realisable gain. (Script output shown above; this is a relative
comparison only — the trace is a greedy 8-row scenario with mean τ=2.966, not BASE's sampled
τ=2.055, so absolute sim hit rates are NOT calibrated to the 52% baseline.)

---

### IDEA byte-aware cross-pool slot allocation — **KILLED by own test; do not pursue**
- lens / stance: L06 / physicist (the only non-trivial mechanism the lens offers)
- mechanism: Reallocate the 2362 arena slots between the 7 format pools by miss-cost per byte
  instead of `share × blocks × 512` (`ExpertStore.cpp:768-782`); only the per-pool `slots` counts
  change, not any expert bytes.
- exact because: changes only which experts are resident; gate/up/down values and all arithmetic
  are unchanged, so greedy tokens and the sampling distribution are identical.
- memory delta: 0 B (same 4.969 GB arena, same 4950M budget).
- gain arithmetic: DERIVED upper bound ≤1 hit-point (§3) → 9.84 MB/token → 1.40 ms/token →
  +0.24 tok/s. Offline constrained optimization (§4) measured **0%** best-case, −6.8% for the
  naive byte-greedy variant. GUESS-free; no path to the +12.21 tok/s needed.
- dead-list check: closest kill = "28 per-layer slots (fixed total memory)", PARTIAL, held-out
  +2.2% est < +5% gate (`SIXTY_SHORTLIST.md` equivalent in `w0-F8a-c.md:36`; README.md:40;
  `28-per-layer-slots/implementation_notes.md:47,52`). Changed condition: none — here pools are
  per-*format* (7), the capacity cliff is 2064 distinct pairs vs 2362 slots (`FACTS.md:92`), and
  `shared pool beats per-block 53.0 vs 48.2` (`FACTS.md:93`) says partitioning already costs hits.
- cheapest offline test: the one already run — LRU per layout on `routes.jsonl` under the
  measured 4.969 GB byte budget; it kills the idea without the model.
- confidence: high that it is dead — premise already implemented (variable-size slots) and the
  byte-constrained search found no improvement.

**Final: 0 ideas from L06 are worth a kill-test slot.** The useful output for R6 is a negative
constraint: treat arena packing as fixed at 2362 format-specific slots; any stack forecast must not
assume >+0.3 tok/s from this lens.
