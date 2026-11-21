# L39 — engine archaeology 2 (thresholds tuned for 15 GB), stance `integrator`

Read: WORKER-RULES, LENSES, FACTS, spec.md, README, SIXTY_SHORTLIST, 72 tasks, FACTS §Dead,
`~/.kaplumba/bin/splash-chat`, `wt-59-t4i/runtime/model/{ExpertStore.cpp,ExpertReadAhead.hpp,ExpertLookahead.hpp,SsdReaders.hpp,RuntimeArenas.hpp}`,
`SlotRecycler.cpp`, sibling W1 reports L39-arch/phys, L08/L17/L20/L22/L38-inte. Read mode: no model, no build,
no edit outside this file.

## Integrator finding first — the pair and the blocker

The L39 knobs are not speed levers on their own (L39-phys/arch: 0 ideas, hard ceiling 13.2 tok/s for the byte
part, 23.1 for the whole envelope). Their value is as **the dial that sets the size of a window another lens
fills**, or **the protection a better policy needs**: (a) a speculative cap is worth more the better the ranking
it protects, and (b) `DEFER_AHEAD_WAIT`'s forced wait is dead host time that L22's movable fixed work can occupy.
Alone both are flat; coupled, the threshold creates the condition in which the other mechanism pays.

**What the shipped stack does that blocks this lens:** `SPLASH_EXPERT_READ_AHEAD=baseline`
(`splash-chat:28`) means *unbounded speculative groups* — the parser gives `maxSpeculativeGroups=0` for Baseline
(`ExpertReadAhead.hpp:14-18,42-51`), so the only brake is `PREFETCH_LIMIT=10` experts per block
(`splash-chat:30`; `ExpertStore.cpp:2146,2264,2394,3517`) plus depth 1+8 (`ExpertStore.cpp:2394-2408`).
Speculative groups `claim()` and `evict()` the **same** arena as demand (`ExpertStore.cpp:2660-2668`, trace fields
`:2684-2691`), so at 10.7 GB the shipped cap has no relationship to the number of free slots. The engine already
computes `room = freePlaces − plan.reserve` with `plan.reserve = plan.capacity` (`ExpertStore.cpp:2949,3735`),
but that room bounds *groups*, while `PREFETCH_LIMIT` counts *named experts* — the two are not the same budget.
That mismatch is the 15 GB inheritance L39 is meant to find.

### MEASURED changed condition I derived (this report)

Streaming `69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` (81.9 MB; `python3` counter, cycle = `number//48`,
48 layers/cycle, shared expert 512 excluded):

```
cycles=592  distinct (block,expert) pairs/cycle: min=1409 median=2085 p90=2307 max=2764
cycles with >2362 pairs (arena capacity): 34
occupancy: median 2085/2362 = 0.883, p90 0.977; same trace at 4464 slots = 0.467
```

So the 10.7 GB arena runs at **88% (median) / 98% (p90)** of its per-cycle distinct-pair working set, versus
**47%** at the 15 GB config's 4464 slots (FACTS.md:53,91). This sits exactly on the documented capacity cliff
("~2064 distinct pairs per cycle"; 1945 slots → 10.7% hit, FACTS.md:92). Consequence: at 2362 slots the marginal
cost of one speculative eviction is nonlinear, while at 4464 it is ~0. The flat sweeps at 11.46 GB / 2736 slots
(PREFETCH_LIMIT=16 noise — `69…/implementation_notes.md:337`) were at 76% occupancy, still off the cliff. That
is a numeric changed condition, not a proof of gain.

---

### IDEA 1 — Cliff-aware speculative cap × L01 ranking (the cap protects a *good* ranking)
- lens / stance: L39 (speculative thresholds) × A/L01 (replacement at 2362 slots) — integrator pair.
- mechanism: Make the speculative cap a function of live arena occupancy instead of the fixed 10. Concretely:
  derive the per-block cap from `room = freePlaces − plan.reserve` (`ExpertStore.cpp:2949,3735`) rather than only
  `PREFETCH_LIMIT` (`:2146,2394,3517`), and/or switch `READ_AHEAD` from `baseline` (unbounded groups,
  `ExpertReadAhead.hpp:14-18`) to the already-implemented `bounded:N` (`:42-55`), with N chosen so that
  `distinct demand pairs + admitted speculative groups ≤ 2362 − reserve`. Pair this **jointly** with L01's better
  replacement policy at 2362 slots: a better ranking makes each retained slot more valuable (larger hit loss per
  speculative eviction), which lowers the optimal cap; a lower cap stops speculation churning the better ranking.
  Neither alone is the idea — the multiplication is `cap ↓ × rank quality ↑` at 88–98% occupancy.
- exact because: only which *speculative* reads are issued and which arena slots they claim changes. The exact
  pass still stages every routed expert, demand-first (`ExpertStore.cpp:2125,2146-2160,2876-2905`); router logits,
  expert kernels, verify rows, q and the `u·q<p` rule are untouched. Greedy tokens and the sampled distribution
  are identical.
- memory delta: 0 MB; possibly fewer concurrent in-flight reads. Arena 4.969 GB and staging 0.220 GB unchanged
  (FACTS.md:53-54); Cached Files can only fall. No mlock / file-backed arena.
- gain arithmetic: two anchors from FACTS — cutting all 12.4% unused prefetch = 13.2 tok/s (`:141`), and perfect
  replacement (Belady @2362, 74.2% hit vs LRU 53.0%) = 19.0 tok/s (`:36-38,91,143`). The pair's *bound* is the
  LRU→Belady gap valued at ≤6.8 tok/s over BASE, but the realised fraction is a **GUESS** until the offline sim;
  the full-envelope stack (`h=1` + R 6.69 − 12.4%) is 23.1 (`:142`), so even a perfect result here is short of
  24.4. Do not add the two anchor tok/s values — they are alternative futures, not increments.
- dead-list check: closest kills — `PREFETCH_LIMIT` 10/6/3 flat @15 GB (`w0-F8e-b.md:23`) and 16 noise @11.46 GB
  (`69 notes:337`); `bounded:8` cut group starts 52,243→31,330 but prefetch bytes stayed 23.4/20.8 GB
  (`w0-F8e-a.md:18`); 05/09/11/14/36/38/39/46/72 D30 prediction/prefetch (`FACTS.md:114`). Changed condition with
  numbers: occupancy 88–98% here vs 76% @11.46 GB and 47% @15 GB (MEASURED above), i.e. the cliff region the old
  sweeps never entered; plus `READ_CACHE=1` makes a "miss" partly a cheap page-cache hit (`f=0.301`, FACTS.md:131),
  which the old sims could not price (L38-inte IDEA 2). This justifies a sim, not a stage.
- cheapest offline test: replay `routes.jsonl` (FACTS.md:100-103) through LRFU@2362 and a candidate L01 policy,
  modelling speculative admissions from `selected`/`verify_rows` (8 rows × 11 routes), sweeping cap ∈
  {0, 4, 6, 10} × policy. Report demand hit %, read bytes/token, unused-prefetch %, and the count of cycles
  crossing 2064 pairs. **Sabotage:** set cap = ∞ and confirm the L01-vs-LRFU hit delta collapses to the single-policy
  baseline; if it does not, the coupling is unproven and the idea dies. No model load.
- confidence: **low-med** — the 88–98% occupancy and the cliff are MEASURED, but every prior cap A/B was flat or
  negative and `bounded:8` did not even move bytes; decisive evidence must come from the offline sim.

### IDEA 2 — `DEFER_AHEAD_WAIT` dead-time × L22/L17 fixed-work tenants (turn a threshold's wait into `h`)
- lens / stance: L39 (read-ahead timing threshold) × C/L22 (host/GPU sync, `h`) — integrator pair.
- mechanism: With `SPLASH_EXPERT_DEFER_AHEAD_WAIT=1` (shipped, `splash-chat:32`; parsed `ExpertStore.cpp:1995`),
  when demand routes an expert whose speculative pieces are still in flight, the engine starts the demand read
  first and defers the wait for those ahead pieces until just before the GPU uses them
  (`ExpertStore.cpp:2005-2031`; the comment at `:1987-1990` bounds the wait to "a few hundred us at most"). That
  bounded wait is host dead time created *by the threshold*. Pair it with L22/L17's movable fixed work —
  pre-read route/job planning (`ExpertStore.cpp:2092-2148`), drafter, or finalize/submit — dispatched into that
  deferred interval on the `staged` tile only, with the same fixed combine order. Cap it at one host step per
  layer, not per expert (per-expert steps were the D2 killer, `w0-F8c-b.md:12`). The threshold supplies the window;
  L22 supplies the tenant; alone neither exists.
- exact because: only the placement of host work relative to an I/O wait changes. Identical reads into identical
  staging spans, identical job tables, identical kernels and combine order, identical q and verify rule.
- memory delta: 0 MB; reuses existing planning structures and `MoeScratch` tile descriptors (`MoE.hpp:200-219`).
  Total stays ≤10.7 GB.
- gain arithmetic: **GUESS upper bound** — if a ~0.3 ms wait occurred at every one of 48 layers, that is ≤14.4
  ms/cycle, i.e. `h += 14.4/32.73 ≈ 0.44` (DERIVED). Frame interpolation h=0→12.19, h=1→14.7
  (FACTS.md:137-138) gives ≤+1.1 tok/s; inside the full combination (h=1 + R 6.69 − 12.4% = 23.1,
  FACTS.md:142) it is a small stackable piece, never 2x. The wait's actual frequency/length at 10.7 GB is
  **NOT FOUND** (no per-command timeline; FACTS.md:48), so the realistic gain may be ~0. Gate: kill if measured
  total deferred wait < 0.5 ms/cycle.
- dead-list check: closest kills — "Overlap-expert-wait / D2+D3" (~0%, `splash-overlap-expert-wait/
  implementation_notes.md:7,54-56`; FACTS.md:117), 12 drafter-critical-path DONE (`README.md:16`), host/dispatch
  fusion ≤4.7% and 0.041 ms/cycle (`w0-F8c-b.md:74`, FACTS.md:119). Changed condition: none of those targeted the
  *specific* bounded wait created by `DEFER_AHEAD_WAIT=1`; they moved reads or fused commands. This re-proposes no
  reader-count or prefetch-limit retune. Still, it inherits the 5%-standalone gate that killed Overlap-expert-wait
  — treat it as sequencing evidence for PLAN-2X, not a funded stage on its own.
- cheapest offline test: no saved 10.7 GB per-command trace exists (NOT FOUND). Cheapest is one instrumented run of
  the existing binary with `SPLASH_EXPERT_SLOT_TRACE` read_start/finish events (`ExpertStore.cpp:100,1882,1931`),
  plus a source audit of `deferred[]` consumption to bound the wait count per layer. Then feed the measured wait to
  `model/frame.py`. **Sabotage:** force `deferAhead=0` in the replay and confirm the derived `h` gain goes to 0.
- confidence: **low** — exactness and the pairing are sound, but the decisive wait duration is unmeasured and the
  measured preceding overlap attempts were ~0%.

## Not proposed (killed on inspection within this lens)
- **AHEAD_READERS / SSD_READERS retune.** `startScheduled(..., aheadReaders=6, ...)` reserves 6 of the 8 pool
  threads for speculative batches (`ExpertStore.cpp:2989-2996`; `SsdReaders.hpp:185-225`) while demand batches use
  all 8 (`ExpertStore.cpp:2125,2180,3148`). Freeing threads is tempting, but AHEAD 8 → −4.6% and AHEAD 4→2 raised
  demand rate yet added +20% bytes and −4% tok/s (`w0-F8e-a.md:21-22`), and `R` has only ≤+3.5% headroom
  (6.47→6.70 GB/s, FACTS.md:86). "Reader count" is on the dead list (`README.md:28`). No changed condition that
  predicts a gain without first proving predictor coverage; L21/L40 must deliver that, not L39.
- **PREFILL_SLOT_MARGIN retune for decode.** Margin 8 vs default 32 (`splash-chat:42`; `RuntimeArenas.hpp:104-120`)
  is a TTFT lever (spec 42); prefill fills already cast no LRFU vote (`ExpertStore.cpp:1538,1584`) and
  `lendSlots` drops highest-index slots with no score test (`SlotRecycler.cpp:427-438`), so neither raising nor
  lowering it changes decode bytes/τ. Decode-side interaction belongs to L08 (w1-L08-inte), not L39.
- **PACKED_MERGE=spec** is already proposed and priced in w1-L39-arch IDEA B; not duplicated here.

## Bottom line
L39 supplies no standalone gain. Its integrator value is two conditional couplings — a cap tied to occupancy ×
better ranking (IDEA 1) and a threshold-created wait × fixed-work tenant (IDEA 2) — both bounded well below 24.4
and both requiring an offline sim / the slot trace before any implementation stage. Freeze the shipped thresholds
for PLAN-2X; do not fund a flag-only retune.
