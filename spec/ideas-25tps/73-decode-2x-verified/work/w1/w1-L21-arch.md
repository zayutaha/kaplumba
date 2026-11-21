# L21 — Router prediction with exact fallback (prefetch only) — archaeologist

## Verdict first
**Zero ideas on this lens reach 24.4 tok/s, and no idea here is worth a live A/B stage.** Every
router-predictor mechanism in the shipped tree is either (a) already measured dead, (b) cannot run on the
shipped IQ3_S quant without a checkpoint that is not on disk, or (c) mathematically capped far below 2x by
the FACTS numbers. I give two records below only as *stackable minors / killable experiments*, with the
bound that proves they are not the 2x path.

## Why prefetch was flat before (72 D30) — the thing the lens explicitly asks
D30 (`SPLASH_D30_PLE_PREFETCH=1`, S=1, key = (final committed position, anchor token, full history), reusing
the 24–25 MiB PLE row cache) **mechanically worked**: hit 0.435→0.485 (+5 pp), decode reads −10%, mean host
stage 1.790→1.623 ms (−9.3%), greedy md5 4/4, swap growth 0; yet tok/s A 9.095 vs B 9.055, paired −0.11,
spread 0.80, stage p50 unchanged 2.048 ms — `72-sixteen-live-tests/implementation_notes.md:121-128`,
`:tasks.md:30-33`. Two independent reasons, both confirmed on disk:

1. **It shortened the wrong bucket.** At 10.7 GB the fixed work is G = 32.73 ms/cycle and does **not**
   overlap SSD reads (o ≈ 0); the byte term dominates: `wall_cycle = G + B(1−f)/R`, R = 4.84 GB/s,
   f = 0.301 (FACTS §Frame:131-135). D30 saved ~0.17 ms in the host *staging* bucket. The closed ledger
   has demand expert wait 65.80 ms and GPU kernels 41.03 ms vs host staging 10.78 ms (FACTS:40-47).
   Saving 9% of a non-bottleneck bucket is invisible in tok/s — exactly what the flat stage p50 shows.
2. **Its "hit" never became fewer physical bytes.** FACTS:25 records MB/token 450→452 for D30: the +5 pp
   console-hit did not move bytes. FACTS:135 attributes this to the D30 custom binary lacking `READ_CACHE`,
   so f = 0; in the shipped config the OS page cache already serves ~30% of bytes (FACTS:87-88,131), so a
   row-cache hit mostly changes *which* cache serves the byte, not whether the SSD is touched.

**Rule extracted for L21:** a router prediction is worth anything only if it removes a **demand** expert read
from the critical path *before that read is issued*, and its false-positive bytes must cost less than the
saved bytes at the effective marginal price 0.142 ms/MB (FACTS:24). "Hit rate up" is not a success metric.

## Archaeology — dormant predictor code in `wt-59-t4i` (read-only)
- **`SPLASH_EXPERT_TOKEN_TABLE=N`** — default OFF. `runtime/model/ExpertStore.cpp:3759-3776` (N layers,
  1024 entries, permille 600, limit 10); learner/predictor in `runtime/model/TokenExpertTable.hpp:11-22,52-94`
  (source comment: "same token: ~8 of 10 experts shared; adjacent positions: <1"); cycle-start prefetch of
  block 0 in `ExpertStore.cpp:3263-3285` and next-block seeding in `:2144-2170`; **accuracy counters already
  built** at `:3188-3261` (`layer.predicted`, `predictedRouted`, `missedPredicted`, `issued`, `evictions`).
  This is the only predictor that can run on the shipped quant with no checkpoint. It is tuned for the
  *first N layers only*, i.e. a 15-GB-era assumption that early layers carry the reuse.
- **`SPLASH_EXPERT_PREDICTOR_ADMISSION`** — default OFF, a learned fp16 ranker over early-router scores
  (`runtime/model/ExpertPredictor.hpp:14-16,43-48`), admitted via
  `ExpertStore.cpp:2458-2504,3351-3365`; budget 8 experts / 256 MB (`:3790-3793`). **Dead on arrival at
  10.7 GB:** it requires `SPLASH_EXPERT_PREDICTOR_SHADOW_DIR` + SHA identity (`:3805-3822`) and the active
  path throws unless quant ∈ {IQ2_XS, Q2_0} (`:3810-3812`), while the shipped IQ3_S maps to identity 3
  (`ExpertPredictor.cpp:176,240-243`). No matching checkpoint found on disk. Tuned for a different model.
- **`SPLASH_EXPERT_COLD_SCORE_CHECKPOINT`** — default OFF, frozen 8-row call-level nominator, 12 experts /
  256 MB (`ExpertStore.cpp:3835-3858`; `ColdScorePredictor.cpp:166-196`). Needs a checkpoint; not on disk.
- Already ON and therefore not archaeology: `PREFETCH_DISABLE=0`, `EARLY_AHEAD=1`, `LOOKAHEAD_PARTIAL=1`,
  `REUSE_DOWN=1` (FACTS:10); shipped 1-layer lookahead is the working "router prediction with exact
  fallback". Deeper chains were measured worse (`spec/splash-deep-lookahead-default/tasks.md:5-6`: d1 13.37
  → d2 12.25 → d6 8.15 tok/s, MB/tok 254→288).

## Offline accuracy / wasted-bytes measurement (DERIVED, from a script I ran on saved data)
Script: stream all 78 MB of
`spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl`, 28,416 decode records = 592 cycles ×
48 blocks; active rows = the first `verify_rows[0]` entries of `row_contexts` (this is the engine's
`row % SPLASH_TARGET_VERIFY_ROWS < verified[...]` rule); per layer take the union of routed experts over
active rows (sentinel 512 excluded); 27,824 consecutive-layer pairs. Output:

```
|S_L| avg 20.59 experts   |S_{L+1}| avg 20.49 experts
predict L+1 from L's routed set: precision 0.0481, recall 0.0483
false positives 19.60 experts per layer-pair
```

At 2.405 MB/expert (FACTS:70) that is **47.1 MB/cycle of false-positive reads** if such a prediction were
admitted — 4.9% of the 971 MB/cycle total (FACTS:15). Conclusion: the *cheap* predictor variant ("reuse this
layer's routes for the next layer") is strongly negative. This does **not** measure the trained ranker or the
token table (no token ids / checkpoints in that trace); it bounds the no-training variant.

**Break-even algebra for any predictor at 10.7 GB** (DERIVED from FACTS:70,131,15): with K predicted experts
per cycle, precision p, c = 2.405 MB, f = 0.301, R = 4.84 GB/s,
`Δcycle_ms ≈ (2p−1)·K·c·(1−f)/R` (saved true positives minus read cost of false positives; eviction cost
extra). Break-even is **p = 0.50**. With the engine's K = 8 admission budget
(`ExpertStore.cpp:3790-3793`) and the best agreement ever measured for these ideas, p = 0.85
(dead 05: 79–88%; dead 11: 70–90%), the ceiling is `0.7·8·2.405·0.699/4.84 = 1.95 ms/cycle` → 0.95
ms/token → **12.19 → ≈12.35 tok/s (+1.3%)**, inside one ABAB spread. To gain even +2 tok/s needs K ≈ 67
experts/cycle, ~8× the engine's budget. Perfect replacement at 2362 slots is 74.2% Belady
(FACTS:36-38) → ≈19.7 tok/s; that is the hard ceiling for this family, below 24.4.

## Dead-list check (FACTS §Dead:113-122; README.md:8,13,15,28-30)
Closest kills: **05 shadow-routing-prefetch** (agreement 79–88% (<85% gate early layers)), **11
token-table-prefetch** (precision 70–90%, ABAB on/off showed no tok/s gain), **09 margin-aware-overprefetch**
(+20% bytes, no tg/s), **Markov expert predictor** (79% recall only at 128 candidates), **72 D30** (+5 pp
hit, flat tok/s), **deeper lookahead** (d2+ slower). Nothing changed that invalidates those kills: same
engine lineage, same model, smaller arena. The one genuinely new fact is the *diagnosis* (FACTS §Frame)
that these ideas were judged by hit rate when the bottleneck is demand bytes — but applying that diagnosis
makes their case weaker, not stronger, because it exposes the false-positive byte cost (47.1 MB/cycle above).

---

### IDEA L21-a — Re-price the dormant token table as a byte-governed prefetch (stackable minor, NOT a 2x path)
- lens / stance: L21 / archaeologist.
- mechanism: Enable `SPLASH_EXPERT_TOKEN_TABLE=N` (default off, `ExpertStore.cpp:3759-3776`) but cap admitted
  bytes with the *existing* predictor-admission governor idea: only seed `tokenTableSeed` (`ExpertStore.cpp:
  3293-3304,2150`) when the predicted expert is not resident/in-flight and its 2.405 MB fits a per-cycle
  byte budget; count `missedPredicted` / `issued` (`:3200-3260`) as the accuracy signal. No engine change
  beyond wiring the budget; exact path untouched — wrong predictions only cause extra reads.
- exact because: predictions only choose which bytes are read early; the exact router still routes the
  verified rows and computes all top-10 experts. No expert skipped, no top-k/q change. (Same invariant as
  `TokenExpertTable.hpp:15-16` and D30's "no draft token in key → no invalidation needed".)
- memory delta: table at 1024 entries × N layers — `bytes()` at `TokenExpertTable.hpp:48`; ≈ (2 + 12·2 +
  4) B × 1024 ≈ 34 KB/layer, ≤0.4 MB for N=12. No arena or Cached Files growth; total stays ≤10.7 GB.
- gain arithmetic: DERIVED. K=8, p=0.85 → 1.95 ms/cycle saved → 12.19 → ≈12.35 tok/s (+1.3%).
  Break-even p=0.50. With p=0.70 (dead 11 low end) the net is negative. Hard ceiling (Belady 74.2%) ≈19.7
  tok/s (FACTS:36-38), so this cannot contribute to 24.4.
- dead-list check: re-proposal of killed 11 / 05 / D30. Changed condition claimed: none of those measured
  tok/s with a byte-governed admission at the 10.7 GB shared-pool config *and* the new diagnosis that the
  relevant metric is physical bytes, not console hit. But the new diagnosis itself predicts +1.3%, so the
  re-proposal is not worth a live stage; it needs the offline accuracy counters first.
- cheapest offline test: no model load — replay `routes.jsonl` with a Python reimplementation of
  `TokenExpertTable::learn/predict` (TokenExpertTable.hpp:52-94) against the same active-row rule I used
  above; compare `missedPredicted` against the 404 miss-experts/cycle baseline (FACTS:15,14) at
  permille ∈ {400,600,800}, entries ∈ {1024,4096}, K ∈ {8,20}. KILL if predicted-miss precision <0.50
  or false-positive bytes > saved bytes.
- confidence: low — ceiling +1.3% is inside measurement spread and the family is dead three times over.

### IDEA L21-b — Use a predictor to *suppress* unused lookahead prefetch, not to add prefetch
- lens / stance: L21 / archaeologist.
- mechanism: Shipped decode wastes 80.78 GB = 12.4% of all reads on unused prefetch (FACTS:13). Reuse the
  dormant token-table prediction as a **negative filter** at `ExpertStore.cpp:2144-2170`: issue a lookahead
  prefetch only if it is corroborated by the token table (or, for layers outside its cover, keep current
  behaviour). This attacks the byte term directly, unlike D30 which attacked host staging.
- exact because: filtering only *removes* speculative reads; demand reads and all expert computation are
  unchanged, so output is token- and distribution-identical.
- memory delta: same ≤0.4 MB table as L21-a; no arena growth.
- gain arithmetic: DERIVED. If all 12.4% unused bytes were removed: B(1−f) 679→595 MB/cycle →
  wall 32.73+122.8 = 155.5 ms → /2.055 = 75.7 ms/token → 13.2 tok/s (+8%), matching FACTS:141
  ("−12.4% bytes: 13.2"). That is an upper bound on a perfect filter; with p=0.85 corroboration the
  realised cut is a fraction of 12.4%, and losing true-positive prefetches raises demand wait. Not 2x.
- dead-list check: closest is D30 (adding prefetch flat) and 09/05/11. Changed condition: this is the
  opposite direction (remove bytes, not add hit) and targets the measured 12.4% waste that those tests
  never isolated. Still bounded at +8% even if perfect.
- cheapest offline test: replay `routes.jsonl` cycle by cycle, model the shipped 1-layer lookahead's
  prefetch set and mark which prefetched experts are never consumed before eviction; measure how many of
  those a token-table prediction would have vetoed, and how many *used* prefetches it would have vetoed
  too. KILL if vetoed-used ≥ vetoed-unused.
- confidence: low — plausible byte saving but no evidence the predictor can distinguish unused from used
  prefetch; D30's "predictor won't help since stage isn't bottleneck" does not apply to this direction, but
  the oracle ceiling is still only +8%.

## Bottom line for the coordinator
Do not allocate an implementation stage or a model-loading A/B to L21. The dormant predictors are
either incompatible with the shipped quant (`ExpertPredictor`, `ColdScorePredictor`), dead (token table,
cross-layer reuse: 4.8% precision measured above), or already on (1-layer lookahead). The family's hard
ceiling is ≈19.7 tok/s (Belady at 2362 slots), so it cannot deliver the 2x target even with perfect
prediction; the only worthwhile use of the saved data here is as a cheap offline KILL test for L21-a/b.
