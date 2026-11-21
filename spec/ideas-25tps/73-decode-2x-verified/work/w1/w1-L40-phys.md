# L40 / physicist — bounds for "shipped flags that hurt at the smaller arena"

Read: WORKER-RULES, LENSES, FACTS, spec.md, README.md, SIXTY_SHORTLIST.md, 72 tasks.md, `ExpertReadAhead.hpp`,
`ExpertLookahead.hpp`, `ExpertStore.cpp` (wt-59-t4i), `splash-chat`. No model, no build, no file edits outside this report.
All "tok/s" below use the calibrated frame `wall_cycle = G + B·(1−f)/R`, G=32.73 ms, R=4.84 GB/s, f=0.301,
τ=2.055 (FACTS:131,15) and the flags-ON slope 14.76+0.142·MB (FACTS:24). Script output is shown inline;
frame BASE = 11.88 vs measured 12.19 (−2.5%, inside the ±5% calibration band, FACTS:129).

## Hard ceilings (DERIVED — the physicist's deliverable)

| ceiling for the whole L40 family | max tok/s | gain from 12.19 |
|---|---|---|
| remove **all** 12.4% unused prefetch bytes (FACTS:13) | 13.21 | +1.02 |
| same, but only the physically-paid share: 12.4%×(1−f)=**8.67%** (f=0.301, FACTS:131) | 12.78 | +0.59 |
| close **all** churn/hit damage: 52.0% → Belady 74.2% @2362 (FACTS:14,91) | 19.69 (frame 19.02) | +6.8 |
| close only the ≤1-cycle-horizon hit gap: 52.0% → 56.8% (FACTS:96) | 13.32 | +1.13 |
| both byte and ≤1-cycle hit levers, maximal (0.876×176.7/196.5 = −21.3% bytes) | **14.35** | +2.16 |
| L40 both levers **plus** h=1 and R=6.69 from other lenses (FACTS:133,86) | 25.71 | needs both other lenses |

Derived arithmetic (all from cited FACTS numbers):

```
avg read = 650.76e9 B / 270591 = 2.405 MB   (FACTS:13)
(1) B=971×0.876=850.6 -> wall 155.6 ms -> 2055/155.6=13.21 tok/s
(2) B=971×(1-0.124×0.699)=886.8 -> wall 160.8 ms -> 12.78 tok/s
(3) hit 74.2%: reads/tok=409×0.258=105.5, MB/tok=253.8, 14.76+0.142×253.8=50.8 ms -> 19.69
(4) hit 56.8%: reads/tok=409×0.432=176.7, MB/tok=424.9 -> 13.32
(5) B=971×0.876×(176.7/196.5)=764.9 -> wall 143.1 ms -> 14.35
(6) same B at h=1,R=6.69 -> wall 79.9 ms -> 25.71 (but h,R are NOT L40 levers)
```

**Verdict:** L40 alone is bounded at **≈14.4 tok/s** (+2.2, 18% of the +12.21 needed). To reach 24.4 by
hit/churn alone would need hit = 81.2% (29.2 pt, +29 pt above 52.0%) — **above Belady's 74.2% at this
arena**, so impossible by any admission/policy change. The failed-lens condition is FACTS:37-38 verbatim:
Belady alone ≈19.7. L40 is a supporting ≤+2 tok/s lever; the only route past 24.4 with L40 included needs
h→1 and R→6.69 from L17/L19/L32 to land too. Note the "12.4%" is an upper bound on *bytes*, not on cost:
f=0.301 means ≥30% of it may be page-cache-served, and FACTS:133 says overlap o≈0 today, so some may sit
in the SSD idle gap — the physical price is ≤+0.6 tok/s, not +1.0.

## Flag mechanics checked (why the bound is hard, not a tuning guess)
- Shipped: `READ_AHEAD=baseline`, `PREFETCH_LIMIT=10`, `EARLY_AHEAD=1`, `AHEAD_READERS=6`, `REUSE_DOWN=1`,
  `LOOKAHEAD_PARTIAL=1`, depth 1 (`splash-chat:28-31,37-39`). The env default for the limit is 6, range
  6..16 (`ExpertStore.cpp:2146,2394,3517`), so 10 is a chosen tuning value, not a hard-coded constraint.
- `bounded:N` exists but is off (`ExpertReadAhead.hpp:12-18,42-55`); admission enforces both a free-place
  room check and the group cap (`ExpertStore.cpp:2947-2950,2953-2954`).
- Speculative claims evict a real arena owner and log `evicted_block`/`evicted_expert`
  (`ExpertStore.cpp:2660-2691`). Depth>1 adds up to 8 experts + 16 in flight (`ExpertLookahead.hpp:26-30`).
- Arena is 2362 slots (FACTS:53) vs 4464 at 15 GB (FACTS:91): the **same** fixed limits occupy 1.89× more
  of the arena (DERIVED). Max speculative footprint if all 48 layers prefetch: 18×48=864 = 36.6% of 2362
  vs 19.4% of 4464 (GUESS — number of prefetching layers/cycle is not measured on disk).

---

### IDEA 1 — Cliff-derived speculative admission ceiling (not a tuned N)

- lens / stance: L40 / physicist — the realisable part of the bound.
- mechanism: replace the fixed `PREFETCH_LIMIT=10` + `bounded:N` tuning question with a cap derived from
  the measured working-set cliff: distinct pairs ≈2064/cycle vs 2362 slots ⇒ only **298 free slots (12.6%
  of arena)** may be speculative before demand entries are displaced (FACTS:92,53). In
  `ExpertStore.cpp:2947-2954` admit a speculative group only while `freePlaces − reserve > 298 + margin`,
  and additionally refuse when the victim (`evicted_block`/`evicted_expert`, `ExpertStore.cpp:2684-2691`)
  is reused inside the current or next cycle (routes.jsonl `inverse`/reuse-distance, FACTS:100-103).
  `LOOKAHEAD_REUSE_DOWN` and the depth-1 chain stay ON (see kills below).
- exact because: this changes only the *timing* of speculative residency; the exact pass still stages every
  routed expert and rewrites every provisional buffer (`ExpertLookahead.hpp:6-8`, `ExpertStore.cpp:3446-3466`).
  No routing, verify-row, sampler or format change ⇒ greedy tokens and the sampling distribution unchanged.
- memory delta: 0 MB (same 2362-slot arena; at most fewer transient speculative reservations); total ≤10.7 GB.
- gain arithmetic: hard byte bound +1.02 tok/s (remove 12.4% unused prefetch, FACTS:13/141); physical-only
  +0.59 tok/s (f=0.301); one-cycle hit ceiling 52→56.8% adds +1.13 tok/s (FACTS:96). Max combined
  **+2.16 tok/s → 14.35** (DERIVED, double-count possible — byte and hit cuts overlap, so treat as ceiling,
  not forecast). 24.4 would need +29.2 hit pt > Belady, impossible.
- dead-list check: 09 margin-aware overprefetch added +20% bytes and gained 0 (README:13); 05/11/14/36/38/39
  predictors gave no tg/s (FACTS:114); 72 D30 hit +5 pt, tok/s flat (72 tasks:30-33; FACTS:25,135).
  Changed condition with numbers: all were tuned at 15 GB / 4464 slots; this is derived from the 2362-slot
  cliff (2064 distinct/cycle) that did not exist at 15 GB, and it **cuts** bytes rather than adding them.
- cheapest offline test: replay `routes.jsonl` (592 cycles × 48 layers, `inverse`=slot, `verify_rows`,
  FACTS:100-103) through an LRFU@2362 sim; A/B fixed prefetch-10 vs a 298-slot speculative ceiling;
  report demand hit %, MB/token, unused-prefetch %. Sabotage (AGENTS §3): force the gate to admit over
  capacity and confirm demand hit % drops — else the coverage claim is void. No model, no build.
- confidence: **med** on the bound (arithmetic from measured FACTS numbers), **low** on realising more than
  +1 tok/s (every prefetch-admission predictor on the dead list is 0-for-N; hit effect unmeasured).

### IDEA 2 — Partition the 12.4% before paying for any flag change

- lens / stance: L40 / physicist — tightens the byte bound from +1.02 to +0.59 tok/s and can kill the lens.
- mechanism: the shipped `SPLASH_EXPERT_SLOT_TRACE` emits `read_start`/`read_finish` and
  `slot_claim`/`candidate_slot_reserved` with `evicted_*` (`ExpertStore.cpp:100,1591-1592,2684-2691`).
  Classify every unused-prefetch byte as (a) physical-SSD vs page-cache-served (f=0.301, FACTS:131) and
  (b) issued during demand-wait vs the o≈0 fixed-work window (FACTS:133). Recompute physical bytes/cycle
  and SSD busy % — FACTS:148-149 says busy % at 10.7 GB is NOT measured and names this trace.
- exact because: instrumentation only; no dispatch, route, buffer or sampler change.
- memory delta: 0 MB (log buffer goes to disk).
- gain arithmetic: MEASURED unused prefetch 80.78 GB = 12.4% of reads, 21.1% of prefetch bytes
  (80.78/383.50, FACTS:13). Upper bound +1.02 tok/s; if the 30.1% page-cache share applies, physical-only
  +0.59 tok/s; if most is in the idle gap or cache-served, the true price is ~0 and the whole "flags hurt"
  frame dies without an engine change. No upward surprise beyond +1.02 exists.
- dead-list check: not a re-proposal — it is the measurement FACTS:148-149 requests. Closest is 72 D19
  (SSD ceiling 6.69 < 6.875 gate, 72 tasks:23-25), which measured peak throughput, not busy %/overlap.
  Cross-ref w1-L40-cont IDEA 1 (same trace): this record adds the f-based partition that turns a census
  into a *price*, i.e. a go/no-go bound rather than a histogram.
- cheapest offline test: parse slot trace + routes.jsonl; histogram read_start phase × cache-served
  fraction; no model load, no build.
- confidence: **high** — it either prices the lens or kills it cheaply; both end the argument.

## Arithmetic kills (recorded so the coordinator need not fund them)
- **Disabling `LOOKAHEAD_REUSE_DOWN`**: it reuses a down projection the provisional pass already computed
  (`ExpertLookahead.hpp:147-155`); turning it off adds recompute, saves 0 bytes, and touches the fixed-G
  term — signed wrong at a SSD-bound config. Gain ≤0. (Contrarian w1-L40-cont:9 agrees from source.)
- **Switching chain `router`→`full`**: full reads ~20 MB/token fewer but costs more GPU; the 20 MB is worth
  only 0.142×20=2.84 ms/token → 12.19→12.30 tok/s (frame) or 12.66 (flags-ON slope). At 15 GB router won
  15.7 vs 14.6 (`ExpertLookahead.hpp:123-126`) because of compute, a win that survives at 10.7 GB. **Not a lever.**
- **Depth>1 / deeper chain**: already dead (README:28; FACTS:115) and bounded by the one-cycle horizon
  ceiling above; do not re-propose.
- **Raising prefetch/admission to "help"**: 09 already showed +20% bytes for 0 gain (README:13); the byte
  ceiling is symmetric — more speculative bytes can only move tok/s down.
