# L06 — Arena packing efficiency — stance: integrator (w1-L06-inte)

**Integrator verdict.** The headline L06 mechanism (variable-size slots / padding) is already built and
is worth ~0: I agree with `w1-L06-phys.md:3-8` and `w1-L06-cont.md:3-7`, and `w1-L02-inte.md:17` has
already booked L06 = 0. This report adds one *structural* angle the two other L06 reports did not
exercise: **two per-format pools contain a single block each, and the planner pins all 512 of their
experts** (`ExpertStore.cpp:557,633-640,768-776`). That is ~2.45 GB = 49% of the 4.969 GB arena
(DERIVED) which no replacement policy (L01) and no capacity gift (L02) can touch. It is a gate on
those lenses, not a byte-packing trick. One flag-only candidate survives with LOW confidence; R6
should book **0** until a 10.7 GB status dump settles the pinning question.

### IDEA Unpin the two single-block format pools, then re-spend their slots in the hot pools
- lens / stance: L06 / integrator (structural packing, not slot-size packing).
- mechanism: `Geometry::streams(layout) = streamAll || blocks[layout] > 1`
  (`ExpertStore.cpp:557`) and `slotsAt()` returns `all = blocks*512` when `!streams`
  (`ExpertStore.cpp:768-776`). The shipped model has 7 format layouts over 48 blocks, with block
  counts 15/14/9/5/3/1/1 (MEASURED: `python3` stream over `69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl`,
  28,416 records, key `(formats[0],formats[2],formats[4])`; `formats` is routed/shared gate,up,down per
  `runtime/ops/MoeTrace.hpp:58`). So layouts `(7,7,43)` and `(1,1,2)` are pinned at 512 slots each.
  Set `SPLASH_STREAM_ALL_BLOCKS=1` (`ExpertBlockPolicy.hpp:45-54`) so they stream at the 128-slot floor,
  then set `SPLASH_EXPERT_SLOTS_BY_LAYOUT=635,227,681,136,408,128,128` in layout-discovery order
  (`ExpertStore.cpp:401-418,705-735`; constructor honours the table at `:3859-3861`). Same 4.969 GB
  arena, same Metal buffers; only the per-pool `slots` counts and which experts reside change.
- exact because: residency only. Evicted experts are re-read from the same bits of `experts.bin`,
  repacked by the same kernel into the same format; router weights, gate/up/down values, verify rows,
  acceptance test and sampler are untouched. Greedy tokens and the sampled distribution cannot change;
  no quantisation, no skipped experts, no new Cached Files.
- memory delta: 0 B. Arena 4,968,955,904 B and 2,362 slots stay (`BASE_1/result.json`,
  `status_idle.streamed_experts.{arena_bytes,slots}`); staging 0.220 GB unchanged; no mlock/file-backed
  arena. Freed bytes are *inside* the same budget, not added to footprint.
- gain arithmetic: per-slot repacked bytes from `QuantFormat.h:149-198` × `GgufImageLayout.hpp:69-74`
  × `ExpertStore.cpp:514-519,3881-3899`: the two 1-block pools hold `512×2,124,800` and
  `512×2,662,400` B; at 128 slots they hold `271,974,400` and `340,787,200` B, so
  **1,838,284,800 B (37% of the arena) is repinned** (DERIVED). Offline LRU on `routes.jsonl` with the
  same byte-budget binary search (budget 4,738 MiB = 4,968,153,088 B, within 0.02% of the measured
  4,968,955,904 B; 592 cycles × 48 blocks, 7 pools, key `(block,expert)`, file order) gives, at
  constant bytes:
  shipped 379/353/227/128/128/512/512 slots → **49.15%** hit over all 1,231,515 row accesses;
  candidate 681/635/408/227/136/128/128 → **68.74%** (+19.6 pt). With per-record dedup (the
  `analyze_routes.py:18-40` definition; global LRU at 2362 = 53.04%, matching FACTS.md:91's 53.0%)
  the same two allocations give 5.89% → 41.17%. Both metrics agree on direction; absolute levels are
  not calibrated to BASE's 52% console hit, so treat the % as a bound, not a forecast.
  Conservative conversion (+19.6 pt): misses/token ×(1−0.6874)/(1−0.4915)=0.615, so
  472.6 → **290.6 MB/token** (FACTS.md:14). With FACTS §Frame (G=32.73 ms, R=4.84 GB/s,
  f=0.301, τ=2.055, h=0): B=0.597 GB/cycle, wall=32.73+86.3=119.0 ms →
  **17.3 tok/s** (DERIVED; +42%). This is *not* 24.4. The same byte cut with the uncalibrated
  perfect-overlap pair (h=1, R=6.69) gives 62.4 ms/cycle → 32.9 tok/s (GUESS — h=1 is not
  calibrated, FACTS.md:133-142).
- dead-list check: closest kill is `w1-L06-phys.md:43-58` (byte-constrained reallocation on the same
  trace, 0% best case, −6.8% byte-greedy). **Changed condition:** that search kept the planner's
  non-streaming rule (1-block pools at 512); this idea changes that rule itself via
  `SPLASH_STREAM_ALL_BLOCKS`, which no spec in `spec/**` has tested live (grep: only source). Second
  closest: README.md:40 "28 per-layer slots at fixed total" PARTIAL +2.2% < +5% gate — different
  granularity (per-layer + isolation) and it never unpinned a format pool. Third: D26's 4,464 slots
  = reverted 15 GB config (`SIXTY_SHORTLIST.md:125`) — explicitly *not* used here (budget unchanged).
- cheapest offline test: (1) one guarded 10.7 GB run with `SPLASH_WARMUP_ALLOC_ONLY=1` and dump
  `status_idle.streamed_experts.cache_pools[]`; if the two 1-block pools do **not** show 512 slots,
  this idea dies without a model run (no 10.7 GB dump exists on disk — NOT FOUND). (2) Re-run the
  two-line LRU script above with the measured per-pool slot counts. (3) Sabotage: force those two
  pools back to 512 and confirm the +19.6 pt vanishes. Steps 2–3 are model-free Python over the saved
  trace and take <2 s.
- confidence: LOW-MED — the mechanism is two existing flags and the direction is robust in both sim
  metrics, but no saved status proves the pinning, the sim is not calibrated to BASE tok/s, and two
  sibling L06 reports book zero. Gate R6 at 0 until step (1) confirms.

## Integrator notes (what multiplies, what the shipped stack blocks)

- **Blocked by the single `share`.** `capacityPlanOf` sets every pool's slots from one scalar
  `share × blocks × 512` (`ExpertStore.cpp:768-782`); the shipped wrapper sets
  `SPLASH_EXPERT_ISOLATE_BLOCKS=0` and neither slot table nor `SPLASH_STREAM_ALL_BLOCKS`
  (`~/.kaplumba/bin/splash-chat:25-48`). So the arena is partitioned by *format block count*, never by
  hotness, and the two 1-block pools cannot give anything up. This also explains why L01's better
  replacement policy and L02's capacity donations only address part of the arena — if the pinning is
  real, a policy gain is capped to the ~51% of bytes that are streamed.
- **L06 × L01 genuinely multiplies, but only after unpinning.** A policy that improves LRU can only
  reorder slots that have a recycler; pinned pools have none. Unpinning first (this idea) enlarges the
  pool L01 operates on; L01 alone on today's layout cannot reach the 2-block pools. Do not add their
  gains — apply L01 after the new slot table.
- **L06 × overlap (L17/L24/R/h) is sub-additive.** FACTS §Frame: `tok/s = τ / (G(1−h) + B(1−f)/R)`.
  A ΔB is worth its full 0.142 ms/MB only at h=0 (today, o≈0, FACTS.md:133). If another lens delivers
  h≈0.5, the same byte cut is worth half; if h=1 it is worth nothing. R6 must therefore stack byte
  cuts and overlap *inside the equation*, never by adding tok/s. Conversely, because h=0 today, byte
  cuts are currently the dominant lever — which is why the pinning question deserves one cheap test.
- **Page cache discounts byte cuts.** `READ_CACHE=1` gives f=0.301 and the flags-on marginal cost
  0.142 ms/MB instead of 0.2068 (FACTS.md:19-24,87-88); D30's +5 pt hit with flat tok/s (FACTS.md:26)
  is the warning that even a real hit rise can under-deliver. The 17.3 tok/s above is an upper bound,
  not a prediction.
- **R6 booking:** 0 tok/s from slot padding or byte-addressed slots (phys/cont kills stand); 0 low
  band from the unpin candidate until the `cache_pools[]` dump confirms 512-slot pinned pools.
