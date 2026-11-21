# L44 (per-layer decomposition) — literature stance — w1-L44-lite

## What the per-layer data actually says (MEASURED, this run)
Streamed all 28,416 route records of `69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` (592 cycles × 48 layers).
`verify_rows[0]` is a 0-based row index (1..8); the active row is at index `v-1` and is *fully resident* in `inverse`
(kNoSlot count = 0 for that row in all 28,416 records), so `inverse` cannot be used as a miss oracle for the row that
matters. Used `selected[(v-1)*11 .. +11]` (10 routed experts, sentinel 512 dropped) as the per-cycle request set.
Script is inline in this report's transcript (python3, streamed, no file kept).

- Requests/cycle are identical in every layer: exactly 10 distinct routed experts (top_k=10, no dups) — MEASURED.
- `dominant_format=12` in all 48 layers — byte-per-miss is ~uniform across layers, so miss *count* ordering ≈ byte ordering — MEASURED.
- What differs ~7× is **routing concentration / reuse**, i.e. which layers can be served from a small cache:

```
layer | distinct experts seen /592 cyc | top-10 share | reuse@1cyc | reuse@16cyc
 0     | 447                           | 8.9%         | 0.079      | 0.042   <- coldest
 1     | 451                           | 8.7%         | 0.124      | 0.045
 2     | 434                           | 12.8%        | 0.147      | 0.065
 6     | 412                           | 16.8%        | 0.169      | 0.075
 7 ATTN| 396                           | 16.5%        | 0.174      | 0.081
15 ATTN| 195                           | 44.1%        | 0.554      | 0.392   <- hottest
23 ATTN| 282                           | 45.1%        | 0.455      | 0.317
31 ATTN| 184                           | 43.4%        | 0.580      | 0.381
39 ATTN| 219                           | 49.7%        | 0.536      | 0.378
40     | 239                           | 44.9%        | 0.544      | 0.369
```
Full 48-layer table was printed in-transcript. Other cold layers (top-10 <17%, reuse@1 <0.18): 0,1,2,6,7,18,22,34,38.
Full-attention layers (3,7,…,47) are systematically hotter than GDN layers; the hot extreme is the *middle* attention
layers 15/23/31/39, not layer 0. This is the opposite of MoE-Lightning's "lower layers reused more" observation —
a negative transfer result worth recording.

## Literature read (papers/engines from knowledge; no web, no new on-disk refs)
- **ProMoE** (NVIDIA 2024) / **EdgeMoE** (2023): allocate cache budget per layer from each layer's own hit-vs-capacity curve, not uniformly. This is EXACT (cache capacity changes which experts are resident, never the routing or arithmetic).
- **MoE-Infinity** (CVPR 2024): per-layer activation predictors + virtual-memory expert cache; the predictor is for prefetch, which is already dead here (FACTS §Dead: 05, 09, 11, 14, 72 D30) — I do **not** resubmit prediction.
- **MoE-Lightning** (2024): lower layers reused more → prefetch them differently. My data refutes the premise here (cold layers are *early*), so its per-layer prefetch rule would be mis-aimed.

Engine fact that grounds the re-proposal: `wt-59-t4i/runtime/model/ExpertStore.cpp:397-428` implements
`SPLASH_EXPERT_SLOTS_BY_LAYER` with an `"optimal"` 48-layer table **scaled to 4,187 slots (9200M / 15 GB)**. The shipped
2362-slot config leaves it empty and uses the planner's block-weighted binary search (`:397-399`). Its cold layers
0/1/2 get 108/114/105 slots and hot layers 15/31 get 64/58 — consistent with the concentration data above, but the
2362-slot optimum has never been measured.

---

### IDEA 1 — Retune the existing per-layer slot table at 2362 slots from the measured hit curve
- lens / stance: L44 / literature (ProMoE, EdgeMoE "per-layer budget from hit-vs-capacity curve")
- mechanism: drive `SPLASH_EXPERT_SLOTS_BY_LAYER` (ExpertStore.cpp:397-428) with a 48-number table whose per-slot allocation is the greedy marginal-hit solution at **2362** slots, derived offline from `selected` over all 592 cycles in routes.jsonl (union over active verify row, + sibling rows for the 8-row union used by the engine). Hand the table to the shipped binary via SPLASH_*; no engine change.
- exact because: only which 2362 experts are resident changes; routing, top_k, quant formats, acceptance rule and sampling distribution are untouched.
- memory delta: 0 MB (same 2362 slots / 4738 MiB arena; only the split among layers changes).
- gain arithmetic: FACTS §Cache sim (69 notes:127-167) gives LRU 53.0% at 2362; idea 28 "per-layer slots" was already estimated at **+2.2% held-out, below the 5% gate** (README:40). DERIVED: +2.2% relative hit (52.0→53.1%) ⇒ reads/token 196.5→192.0 (−4.5), bytes/token −10.8 MB; at FACTS §Frame marginal 0.142 ms/MB ⇒ −1.54 ms/token ⇒ 81.85→80.31 ms ⇒ **12.19→12.43 tok/s (+0.24, +2.0%)**. This is a stackable minor, NOT a 2× lever. Even the Belady ceiling (74.2%, FACTS §What 2x requires) is only ≈19.7 tok/s, so no per-layer cache split reaches 24.4.
- dead-list check: closest kills — README:11 "07 layer-aware-eviction no gain vs LRU", README:40 "28 per-layer slots +2.2% est (gate 5% FAIL)", SIXTY_SHORTLIST:125 "D29 miss-heavy layers = shipped slot table", FACTS §Dead "LRFU/frequency/hot-pin/layer-aware". **Changed condition:** every one of those was a static table derived at the 15 GB / 4187-slot regime or a generic layer-aware heuristic; the flag at `:397-428` still hardcodes the 4187-slot "optimal" table. The specific new test is a 2362-slot greedy retune scored under the *new* frame (page-cache f=0.301, marginal 0.142 ms/MB) rather than raw hit points. I do NOT claim this revives the kill to 5%; the honest forecast is ~+2%.
- cheapest offline test: python script over `routes.jsonl` — replay 592 cycles, LRU at 2362 with (a) planner split, (b) greedy marginal-hit split, (c) the `:405-408` "optimal" table downscaled to 2362; report hit%, bytes/token and read-byte histogram per layer. Sabotage: shuffle the table (uniform split) — the greedy split must lose ≥2 pt hit or the script proves nothing. No model, no build.
- confidence: **low** — mechanism is sound and exact, memory-free and already flag-gated, but the prior 2.2% estimate and the 19.7 tok/s Belady ceiling cap it far below the 24.4 target.

### IDEA 2 — Pin the hot-layer expert set, let cold layers run on demand (ProMoE proactive caching + MoE-Lightning overlap)
- lens / stance: L44 / literature (ProMoE "proactively cache high-reuse experts"; MoE-Lightning compute/memory overlap)
- mechanism: reserve ~8 slots/layer for the top-10 experts of the concentrated layers (15/23/31/39/40/44, top-10 share 40–50%, reuse@16 ≈0.38) and mark them non-evictable in the slot table; spend the freed slots on the cold layers (0,1,2,6,7,18,22,34,38). Cold-layer misses are then hidden by per-arrival compute (L18/L20), not cached.
- exact because: residency and scheduling only; experts still all read and computed, combine order fixed.
- memory delta: 0 MB (within the same arena).
- gain arithmetic: DERIVED upper bound from my reuse@1 table — hot-layer hits are already 0.45–0.58 at lag 1 and LRU already keeps them (README:11 says hot-pin *hurt* in sim, −7.5 pt for idle prefetch), so the movable mass is the ~10×(1−0.55)=4.5 cold misses/cycle out of ~2064 distinct pairs/cycle (FACTS §Cache sim) ≈0.2% of read bytes ⇒ <+0.05 tok/s. The overlap half is L18/L20's gain, not L44's.
- dead-list check: SIXTY_SHORTLIST:127 "D27 persist hot set" KILL; README:11 "hot-pin hurt in sim"; SIXTY_SHORTLIST:114 "D14 overlap-biased q̃" KILL; prefetch kills in FACTS §Dead. Changed condition: none measurable — I flag this as **effectively dead** and include it only so the coordinator does not re-spawn it from the per-layer data.
- cheapest offline test: same routes replay with a pinned-bit LRU; if hit% ≤ baseline LRU by >0.5 pt in held-out cycles, kill immediately (expected outcome).
- confidence: **low** (premise already refuted in sim; benefit is L18/L20's, not per-layer's).

## Bottom line for the coordinator
Per-layer decomposition is real and large (~7× reuse spread across layers), but every *per-layer cache* lever in the
literature maps onto an existing flag or an existing kill (README:11, README:40, SIXTY_SHORTLIST:125, FACTS §Dead).
Best honest per-layer contribution is IDEA 1: a free, exact, flag-only **~+0.2 tok/s** stackable minor. It does not
move the needle toward 24.4; do not spend a live A/B slot on it unless the stack has spare time. The 2× levers remain
the frame ones in FACTS §Frame (hide fixed time h, raise page-cache fraction f, cut the 12.4% unused prefetch) — none
of which are per-layer, so L44 is not a path to 2×.
