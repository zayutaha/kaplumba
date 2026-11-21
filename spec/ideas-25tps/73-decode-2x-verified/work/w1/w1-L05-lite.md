# L05 / literature — sub-expert granularity (gate/up/down split, partial residency, per-matrix eviction)

**Bottom line: 0 idea records.** The literature on fine-grained / sub-expert MoE offloading is real, but every
published method that splits an expert into smaller residency/compute units pays off only when the sub-units have
*different access frequencies* (sparse or skewed within-expert activation). Splash's routed experts are dense
per token — gate, up and down are always consumed together in one fused pass — so the fine-grained methods'
precondition is absent and the byte/hit-rate bound is zero (independent confirmation of `w1-L05-phys.md`). The
one literature mechanism that does transfer (stream sub-matrices and compute each as it lands) is an *overlap*
lever, not a cache lever; it lives in L18, is already partly shipped, and is bounded by the frame to ≤20.3 tok/s
even at full SSD rate — short of 24.4. I detail the survey and the kills so the zero is auditable.

## 1. Literature survey — fine-grained / sub-expert offloading (paper facts from memory, no disk source)

| Work (year) | unit of offload / residency | bit-exact? | Why it wins there | Transfers to L05 here? |
|---|---|---|---|---|
| **PowerInfer-2** (USENIX ATC 2024) | matrix / neuron-cluster, "compute while loading" | streaming itself exact (the published system also uses lossy quant elsewhere) | fine-grained transfer overlapping fine-grained compute; hot/cool neurons | mechanism maps to L18 (overlap), **not** to cache hits; no within-expert skew here |
| **fMoE** "fine-grained expert offloading" (2025) | expert block / multi-granularity cache | weight bits kept exact, placement changed | exploits unequal sub-block reuse frequencies | sub-block reuse is uniform here (all three planes co-consumed) → no gain |
| **FlashNeuron** (2022) | tensor tile, prefetch-and-overlap | exact (training, full precision) | tile-level overlap of SSD→GPU with compute | same as PowerInfer-2: an overlap idea, a different lens (L18/C) |
| **EdgeMoE** (Yi et al. 2023) | per-expert compressed weights, decompress-on-load | **lossy** (expert-wise bitwidth adaptation) | keeps more experts resident via compression | forbidden by exactness (FACTS spec §Non-goals); compression format fixed |
| **PowerInfer** (USENIX ATC 2023) | neuron (hot/cool), sparse FFN | sparse-activation exact | ~large fraction of neurons inactive per token | Splash top_k-10 experts are dense over the full 2560-dim hidden; no inactive sub-unit |
| **MoE-Infinity** (2024), **Fiddler** (2023), **Klotski**, **ExpertFlow**, **MoE-Lightning**, **DAOP**, **LLM-in-a-flash** | whole expert (+ gate-activation prefetch / layout) | mostly exact | expert-activation locality + prefetch | whole-expert granularity (not L05 at all); their prefetch family is already dead here (72 D30, token-table prefetch — FACTS.md:114) |

Conclusion of the survey: **no published sub-expert method is both exact and new-and-applicable here.** The ones that
split finer than an expert either (a) exploit within-expert sparsity/skew that Splash does not have, (b) are lossy,
or (c) are overlap tricks already in another lens.

## 2. Why the literature precondition fails in Splash (DERIVED)

- Gate, up and down share one `slotTable` entry and are issued as one fused pass: `runtime/ops/MoE.cpp:160-169`
  (fused gate_up kernel) and the down pass at `MoE.cpp:215`; `moe_expert_slab.h:89-91` indexes all planes from one
  slot. The three pieces have **identical access events** — the joint event is degenerate, so no per-piece LRFU /
  frequency signal can differ (this is the dominance argument in `w1-L05-phys.md:11-24`).
- The model is a dense top_k-10 FFN over hidden 2560, intermediate 640 (`FACTS.md:65-69`): every routed expert
  consumes all of gate, up and down on every use. There is no PowerInfer-style "cool neuron" to leave on SSD.
- Byte bound: at fixed arena B = 4738 MiB (`FACTS.md:53`) a whole-expert resident set weakly dominates any split
  (same full-hit count, no fewer bytes). The only residual is knapsack integrality ≤ largest piece = IQ4_NL down
  921,600 B = **0.0186%** of the arena (`w1-L05-phys.md:26-28`; piece sizes `w0-F5-b.md:15`), i.e. below noise.
- Therefore **Δbytes/token = 0 → Δtok/s = 0**; 12.19 stays 12.19 and the full 12.21 tok/s gap to 24.4 remains
  (`FACTS.md:14,31-38`).

## 3. The one transferable literature idea — and why it still cannot reach 24.4

PowerInfer-2 / FlashNeuron style "stream each sub-matrix, compute it on arrival in fixed combine order" is exact
(same arithmetic, fixed reduction order) and does not change residency or hit rate. It is a pure overlap lever:
it targets h (fixed GPU+host time hidden under SSD reads) in the FACTS frame, which is L18/L20, not L05.
- Even **perfect** overlap (h=1) plus full SSD rate (R=6.69) gives only **20.3 tok/s** (`FACTS.md:136-143`),
  because the byte term still dominates; 24.4 additionally needs a page-cache fraction f≈0.45 or a byte cut
  (`FACTS.md:144-147`). Fine-grained streaming supplies neither.
- Its read-side variant was measured dead: `SPLASH_DEMAND_PIECE_BYTES` at 524288/262144 B is output-identical but
  has no speed or read-latency gain (`spec/splash-sampled-tgs/evidence/demand-pieces-ab.md:43-46`, medians
  14.3/14.3/14.0 tok/s, ms/batch 1.599/1.563/1.602). So the "compute each piece as it lands" idea has no
  measured read-side headroom here, and the shipped `REUSE_DOWN` already captures the compute-side reuse
  (`w1-L05-phys.md:50-56`).

## 4. Dead-list check (FACTS.md:38-39 / WORKER-RULES rule 7)

- Closest kill: **D10 — Cache per projection (down only)** — KILL: down-only reads ≥57% of expert bytes vs
  25% whole-LRU / 12% whole-Belady → 2.3–4.6× more reads (`70…/ideas/SIXTY_LOG.md:95-101`, table
  `w0-F8d-a.md:14`). No changed condition: the new 10.7 GB numbers (52% hit, 2,046,400 B/expert,
  `FACTS.md:14,68-70`) make splits worse, not better.
- **D09 byte-weighted eviction** +1.07 hit-pt < +5% gate (`SIXTY_LOG.md:87-93`; `w0-F8d-a.md:13`); **D07
  victim cache / page-cache L2** marginal ≤7.25% hits, 7–7.5% slower (`w0-F8d-a.md:11`); the demand-piece A/B
  above. No new measurement invalidates any of these, so any L05 re-proposal is dead on arrival.

## 5. Cheapest offline test (only if the coordinator distrusts the dominance proof)

Replay `69…/t3/oracle/routes.jsonl` twice at equal arena bytes: (A) whole-expert slot cost 2,046,400 B;
(B) per-projection costs 1,211,200 (gate+up) / 835,200 (down) with three independent LRFU stacks. Report
full-hit count and bytes/token. The dominance proof predicts split hits ≤ whole hits and equal-or-higher bytes;
sabotage by making down free to cache should flip it, proving the test discriminates. Expected verdict: KILL.
I did not promote this to an idea because a zero byte bound cannot change tok/s.

## IDEA RECORDS: 0

Reason: for three projections consumed together in one fused pass, sub-expert granularity is byte-neutral and
hit-dominance-negative at fixed memory (§2); every concrete split is either strictly dominated or needs a hit
rate above Belady@2362 (74.2%, `FACTS.md:36-38`), and the only literature mechanism that transfers is an overlap
lever in L18 whose read-side form was measured dead and whose ceiling (20.3 tok/s) is below target (§3).
Confidence: **high** — this is an algebraic domination argument plus a dead-list match plus a live A/B, not a
simulation; it independently agrees with `w1-L05-phys.md`.
