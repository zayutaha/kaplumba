# L44 — Per-layer decomposition (stance: physicist)

## Verdict: ZERO idea records. L44 is a bounded-out lens.

No per-layer strategy can reach 24.4 tok/s, and the only per-layer mechanisms that were ever
measured are either already shipped or lose to the shared pool. Do not spend kill agents here.

## Data (all MEASURED offline, streamed from `69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl`, 82 MB, no model loaded)

Script: one pass keyed by `(block,expert)` per `analyze_routes.py:22-38`; LRU/Belady caps = 2362.
Aggregate sanity: LRU **53.0%**, Belady **74.2%** — exact match to `FACTS.md:91`. 28,416 route
records (592 cycles × 48 layers), 1,231,515 distinct-key accesses.

- **Per-layer LRU hit spans only 47.9% (layer 1) to 62.5% (layer 31); Belady 70.1% (layer 34) to
  80.8% (layer 31).** No pathological layer.
- **Misses track access volume, not layer identity.** Top miss layer is only 3.5% of all misses
  (layer 0, 20,529); top 8 layers = 22%. GDN layers (36) = 77.6% of accesses and 78.9% of misses;
  12 full-attention layers = 22.4% of accesses and 21.1% of misses. Per-layer miss share ≈ access
  share, so there is no "miss-heavy layer" concentration to exploit.
- **Private per-layer partitions all LOSE to the shipped shared pool** (sim, 2362 total slots,
  LRU inside each partition): equal 48.2%, scaled-4187 "optimal" table 48.6%, by-access-volume
  49.6%, by-distinct-experts 49.2% — i.e. **−4.8 … −3.4 pp vs 53.0% shared**. Equal = 48.2%
  reproduces `FACTS.md:93` exactly. The arena's power is borrowing; a per-layer quota forbids it.

## Hard bound (DERIVED from FACTS)

Any per-layer replacement policy is a policy over the same `(layer,expert)` request stream, so its
hit rate is ≤ global Belady = 74.2% (`FACTS.md:91`), the offline optimum already keyed per layer.
Via the calibrated frame (`FACTS.md:128-145`; `model/frame.py` run: `Belady 74.2% (x=253.8) -> 19.02`):
Belady ⇒ 253.8 MB/token ⇒ **19.0 tok/s**. That is the absolute ceiling for this lens,
**5.4 tok/s short of 24.4**, and it needs full multi-cycle future knowledge that the shipped
1-block lookahead cannot supply (`FACTS.md:96-97`: H≤24 blocks = LRU exactly).

## Realisable part (small, and already partly shipped)

- 1 pp of hit = 9.84 MB/token (409 routed/token × 0.01 × 2.405 MB/read; `FACTS.md:14,70`).
- Best surviving per-layer idea (idea 28, per-layer slots) was **+2.2% held-out, below the 5% gate**
  (`ideas-25tps/README.md:40`; `SIXTY_SHORTLIST.md` survivors note) ⇒ 12.19 × 1.022 = **12.46 tok/s**.
- Layer-aware eviction: no gain vs LRU in sim (`README.md:11,17`; `FACTS.md:115`).
- "Miss-heavy layers" allocation is already the shipped slot table: `SPLASH_EXPERT_SLOTS_BY_LAYER`
  with a baked-in "optimal" 48-layer table — but that table is sized to 4,187 slots for a 9,200M/
  15 GB arena (`wt-59-t4i/runtime/model/ExpertStore.cpp:414-427`), whereas 10.7 GB uses the
  planner's block-weighted binary-search default (shipped `splash-chat` sets no slot env var),
  keyed per block. D29 kills the notion that per-layer allocation is new (`SIXTY_SHORTLIST.md:125`).

## Why zero (dead-list check, per WORKER-RULES #7)

Closest dead items and the changed condition required — *none exists*:
- `FACTS.md:115` "replacement: LRFU/frequency/hot-pin/layer-aware, Hawkeye +0.5 pt, horizon-limited
  Belady = LRU" — no new measurement offered.
- `README.md:11` idea 07 layer-aware-eviction KILLED; `README.md:17` idea 17 "layer-aware no better
  than LRU".
- `README.md:40` idea 28 per-layer slots held-out +2.2% (gate 5% FAIL).
- `SIXTY_SHORTLIST.md:125` D29 miss-heavy layers = shipped slot table.
- Retuning the 4,187-slot "optimal" table down to 2,362 is the only untested variant; my partition
  sim shows even the *best* per-layer allocation (by-volume) is 3.4 pp worse than the shared pool,
  so there is no changed condition that could invalidate the kills.

## Cheapest offline test if the coordinator wants a formal confirmation

Already run above (no model): `python3` pass over `routes.jsonl` computing per-layer LRU/Belady
hit and the four private-partition variants. **Sabotage run (actually executed):** swapping the
`(block,expert)` key for a bare expert key (ignoring layer) moves the aggregate from 53.0% to
**100.0%** (all 512 experts fit in 2362 slots), proving the per-layer attribution is live; reverting
the key restores 53.0%.

Confidence: **high** — the bound is rigorous (Belady dominates all policies), the "no concentration"
claim is directly measured on the actual 10.7 GB trace, and every realisable per-layer mechanism is
on the dead list or loses in simulation.
