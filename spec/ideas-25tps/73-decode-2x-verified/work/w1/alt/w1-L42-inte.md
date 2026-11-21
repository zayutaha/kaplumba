# W1 L42 — Multi-turn & time locality — stance: integrator

## Multiplication map (read before the records)

Frame (FACTS.md:128-131; `model/frame.py:9-16`): `wall_cycle = (1-h)G + max(hG, B(1-f)/R)`, `B = x·τ`,
G=32.7255 ms, R=4.84 GB/s, f=0.301, τ=2.055, x=472.6 MB/token. Three consequences (all DERIVED via `frame.py:12-16`):

| Pair | Multiplies? | Arithmetic |
|---|---|---|
| byte cut × overlap h | **yes** | −12.4% bytes: 11.88→13.21 tok/s at h=0, but 20.25→23.12 at h=1,R=6.69. Same byte cut is worth +1.33 vs +2.87 tok/s. |
| hit × page-cache f | **yes**, on the residual | SSD bytes = routed·(1−hit)·(1−f). hit 0.52→0.57, f 0.301→0.35: 0.3355→0.2795, −16.7%. |
| τ × overlap h | **no** | At h=1, io≫G ⇒ `tok/s = R/(x(1−f))`, independent of τ. At h=0 verify-width is already killed (FACTS.md:119). |

**What blocks this lens today.** (1) `o≈0`: the 33 ms fixed GPU/host work does not overlap SSD reads
(FACTS.md:133), so a time-locality prefetch that only moves bytes is flat — D30 hit +5 pt, tok/s flat
(FACTS.md:114; `72-sixteen-live-tests/tasks.md:30-33`). (2) Reuse decays fast: consecutive-cycle overlap of
the first-2-row expert union = **0.3799** (MEASURED, `routes.jsonl`, 28,368 pairs; my recompute), whole-turn
distinct ≈15k pairs vs 2362 slots (`w1-L07-phys.md:27-29`), cross-turn bound +0.2 tok/s
(`w1-L07-phys.md:53-54`) — "replies" cannot be the multiplier. (3) The read-ahead planner already filters
resident experts (`ExpertStore.cpp:2398`), but has **no recency/confidence budget**, and waste is only
counted after the fact (`:3054`, `:1286-1293`): **80.78 GB = 12.4% of decode reads** are unused prefetch
(MEASURED, BASE `result.json` step deltas; FACTS.md:13). (4) Adaptive verify's row cost is a global `a+b·R`
wall-time fit (`VerifyBudget.hpp:18-24`), blind to cache state — and τ will not matter once h>0 anyway.

---

### IDEA 1 — Recency-budgeted read-ahead × compute-on-arrival overlap
- lens / stance: L42 / integrator — pairs time locality (L42) with the read-path waste lever (L40/L17) and the overlap lever (L18/L20). This is the pair that **multiplies** rather than adds.
- mechanism: build a 48×512-byte `last-demanded-cycle` table (≈24 KB) offline from `routes.jsonl`. In `ExpertStore::Impl::startAheadLocked` (`ExpertStore.cpp:2830-2965`) replace the unconditional fill up to `PREFETCH_LIMIT=10` with a per-cycle byte budget spent on speculative groups ranked by recency confidence (keep the existing resident filter at `:2398` and demand priority). Pair it with L18 fixed-order compute-on-arrival so the smaller, hotter read set is computed while the rest streams — that is what moves h off 0. Both halves flag-gated, default off.
- exact because: only *which bytes are fetched early* and which staging place they land in changes; a needed expert still goes through the same demand `pread`+repack path. Routing, weights, verify rows and the fixed combine order are untouched; row-count exactness (`VerifyBudget.hpp:44-46`) is irrelevant here.
- memory delta: +24 KB table/counters; 0 MB arena, footprint or Cached Files. Total stays ≤10.7 GB.
- gain arithmetic: MEASURED unused prefetch 80.78 GB / 650.76 GB decode reads = 12.4% (BASE `result.json`; FACTS.md:13) ⇒ x 472.6→414.0 MB/token. `frame.py`: 11.88→13.21 tok/s at h=0; at h=1,R=6.69, 20.25→23.12 tok/s (DERIVED). With f=0.35 from Idea 2: **24.86 tok/s** (DERIVED; h uncalibrated per FACTS.md:136-149, so this is a conditional forecast, not a measurement). Realisable share of the 12.4% is NOT measured (GUESS).
- dead-list check: closest kills — predictor nomination KILL (`work/w0/w0-F8e-b.md:14`: waste 1.89→3.73 GB, 9.4 vs 9.8 tok/s), 09 margin overprefetch (+20% bytes, flat; `README.md:13`), D30 (FACTS.md:114). Changed condition: those **add** bytes or merely move them in time; this **removes** a waste stream measured at 80.78 GB in the shipped 10.7 GB config (no prior kill had that number), and it changes bytes, which is what the frame says multiplies. Counter-evidence: 34.3% of speculative bytes finish late (`67-decode-2x/discussion/03-answer.md:8`) — if recency does not predict consumption the offline test kills it.
- cheapest offline test: replay `routes.jsonl` + BASE slot trace; at each cycle build the recency table from past cycles, label each candidate group consumed if the (block,expert) is demanded within H cycles, and compare unused-byte fraction under the byte budget vs today's 10-group fill. Sabotage: shuffle the recency scores and require the advantage to vanish. No model, no build.
- confidence: **low-med** — the 12.4% upper bound is MEASURED and the h-multiplication is exact frame arithmetic, but the realisable fraction is unproven and every predecessor in the prefetch/prediction family was killed.

### IDEA 2 — One hot set for the arena and the page-cache L2
- lens / stance: L42 / integrator — pairs time locality with L08's phase-tag mechanism and the f lever; the pair acts on the *same* hot set, so their effects compose on `(1−hit)(1−f)` instead of on disjoint pools.
- mechanism: tag arena fills with the loading MoePhase (already available at `ExpertStore.cpp:1502`); a prefill miss seeds its LRFU score to the recycler minimum while decode fills keep the normal score. In parallel, route prefill expert reads through the existing `F_NOCACHE` fd (`WeightSource.cpp:84-96`) while decode keeps the cacheable `F_RDAHEAD` fd. No slots reserved, no TTFT read-volume change; zero extra slots.
- exact because: only eviction order and the kernel read hint/fd change — same offsets, bytes, staging order and fixed combine order; no output-dependent branch reads the LRFU score (argued in `w1-L08-lite.md:38-42`).
- memory delta: 0 MB footprint (one bit per slot); Cached Files should stay flat or fall, since prefill's 41.25 GB/turn no longer flushes the L2 (`w1-L08-cont.md:19-22`; FACTS.md:17). Satisfies the "Cached Files must not rise" rule.
- gain arithmetic: residual SSD fraction 0.3355→0.2795 (−16.7%, DERIVED) ⇒ x 472.6→393.7 MB/token → 14.54 tok/s alone at h=0,f=0.35; with Idea 1's byte cut x=344.9, at h=1,R=6.69,f=0.35 → **29.84 tok/s** (DERIVED, h uncalibrated). Oracle ceiling for the L08 slice alone is only +1.8% / +0.22 tok/s (`w1-L08-lite.md:12-17`), so this is a stackable sliver, not a standalone path.
- dead-list check: closest kills — 45(a)/P23 protect-decode (KILL: −0.15 tok/s, TTFT +12.7%, `w0-F8b-b.md:9`), D07 victim cache (7.25% page-cache hit, −7% speed; `SIXTY_SHORTLIST.md:84-85`), LRFU/frequency/hot-pin (FACTS.md:114-115). Changed condition: protect-decode **reserved slots** (TTFT breach) and D07 duplicated caching; this reserves nothing, changes no TTFT read volume, and splits by phase. D07 is the strongest counter-evidence and the mincore census (72 T10) should gate it.
- cheapest offline test: 2362-slot replay of `routes.jsonl` with LRFU vs LRFU+prefill-demote; score first-64-row hit at turn starts and Cached Files bytes. Sabotage by *promoting* prefill fills and require first-64 hit not to improve. Plus the `SPLASH_EXPERT_SLOT_TRACE` read_start/finish census (FACTS.md:149) to bound f recovery.
- confidence: **low** — exact and stackable with a genuine residual multiplication, but oracle ceiling +1.8% and every measured relative (protect-decode, D07, LRFU) was flat or negative.

**Deliberately not proposed: L42 × verify-width (L10/L14).** Under full overlap τ cancels out of `tok/s`
(multiplication map above); at h=0 more rows are already killed (FACTS.md:119). My offline recompute on
`routes.jsonl` also shows prev-cycle residency saves only **13.1%** of the marginal experts for added rows
3-4 (12.488→10.847 experts/layer, 28,368 pairs; MEASURED), and the global `a+b·R` cost model
(`VerifyBudget.hpp:18-24`) already prices average row cost. No kill-test slot warranted.

---

## Independent recompute by w1-L42-inte (streaming `routes.jsonl`, no model, read-only)

All numbers below are MEASURED from `69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` (28,416
`type=routes` records = 592 cycles × 48 layers; cycle = `number//48`, block = `number%48`, active row
count = `verify_rows[0]`, active experts = union of rows `0..k-1`, 10 routed ids per row, sentinel 512
excluded). Scripts were one-shot `python3` stdlib streams; `inverse` in this file is NOT a miss counter
for active rows (all active routes are resident after the recorded staged policy) — it was not used.

1. **Active-row distribution:** k=1:3840, k=2:11568, k=3:5808, k=4:2400, k=5:1776, k=6:1056, k=7:672,
   k=8:1296 layer-records. Active union per layer grows 10.00 → 15.96 → 21.01 → 26.20 → 31.01 → 36.30
   → 41.23 → 44.13 experts for k=1..8 (≈5–6 new experts per added row).
2. **Within-turn reuse:** same-layer overlap of consecutive cycles' active unions = mean **0.418**,
   median **0.400** (28,128 layer-pairs; DERIVED from the trace). This is the "time locality" the lens
   lives on — but LRU already harvests most of it (FACTS.md:91: LRU 53% vs horizon-48 Belady 56.8%).
3. **Across replies — reuse collapses:** turn boundaries (5 inter-record timestamp gaps >0.5 s) fall at
   cycles **1, 2, 152, 308, 436**. Same-layer overlap across those boundaries is only **0.098** (n=240
   layer-pairs) versus **0.421** on normal cycle transitions (n=28,128). The "multi-turn/replies" half of
   L42 therefore has almost no time locality to exploit at reply start; it corroborates the +0.2 tok/s
   cross-turn bound (`w1-L07-phys.md:53-54`) and the protect-decode kill (`w0-F8b-b.md:9`). Small caveat:
   only 5 boundaries / 240 pairs.
4. **Marginal cost of a verify row (the idea-1 Idea/verify-width gate, independently re-derived):**
   the next inactive row shares **0.399** of its experts with the active union and adds **6.0** new
   experts per layer. A 2362-slot LRU replay of the whole trace (row-major first use, 2.006 MiB/slot)
   gives 274,629 misses / 842,880 active routes = **975.8 MB/cycle** — within 0.5% of FACTS.md:15's
   measured 971 MB/cycle, which calibrates the replay despite its optimistic 67.4% hit rate (it omits
   lookahead/scratch occupancy). Forcing one extra verify row raises misses to 348,579 = **1238.5
   MB/cycle (+262.8 MB/cycle, +127.9 MB/token at τ 2.055)**. In `frame.py` at fixed τ this is
   11.8 → 9.7 tok/s; because bytes/cycle scale with τ, the asymptotic ceiling is
   `τ·R/(B(1−f))` ≈ **11.5 tok/s** — no τ can reach 24.4 at that byte volume. This is an independent,
   sabotage-grade kill of "more rows help" at 10.7 GB, and it confirms the report's τ×h cancellation.

Conclusion unchanged: the only L42 combinations worth a kill test are the recency-budgeted read-ahead
(Idea 1) and the phase-split hot set (Idea 2); both are stackable slivers, not a 2× path, and cross-turn
time locality is actively hostile (point 3).
