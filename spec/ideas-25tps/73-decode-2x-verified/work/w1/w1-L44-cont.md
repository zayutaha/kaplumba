# w1-L44-cont — L44 (per-layer decomposition), stance = contrarian

## Verdict up front
**Zero ideas.** The premise of L44 — "which layers dominate misses" — is false at 10.7 GB. No layer owns
more than **2.76%** of the per-cycle (layer, expert) working set, adjacent-layer routing overlap is at chance,
and both static per-layer allocation and layer-aware eviction are already killed. Per-layer packaging cannot
reach any of the levers FACTS says can produce 2x (h, R, f, wasted bytes). I give the measurement, the frame
attack, the one non-obvious pattern I found (and why it still does not pay), a data correction, and the only
offline test that would close the lens cleanly.

## 1. The measurement that kills the lens (MEASURED, streamed, no model)
Data: `69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` (81,850,844 B by `wc -c`). 28,416 `routes`
records = **592 cycles × 48 layers**; `block` is the layer, `number // 48` is the cycle
(`wt-59-t4i/runtime/ops/MoeTrace.hpp:163-167`). I counted only live rows (`verify_rows[0]` = 1..8,
`MoeTrace.hpp:155-159`) and excluded the shared sentinel 512. Streaming script, one pass, <1 s.

| quantity | value |
|---|---|
| unique (layer, expert) pairs per cycle | mean **990.2**, min 480, max **2,536** |
| largest layer share of all pairs, 592 cycles | layer 0: 16,196 / 586,202 = **2.76%** |
| smallest layer share | layer 31: 9,843 / 586,202 = **1.68%** |
| adjacent-layer (L, L+1) set overlap ÷ chance | mean **0.99×** over 47 boundaries (min 0.70, max 1.32) |
| experts reused from the *immediately previous cycle* | layers 15 / 31: **61.5% / 62.0%**; layers 0 / 1 / 2: **15.1% / 20.3% / 23.5%** |

These are MEASURED from the script output (pairs by `block`, dedup per cycle; reuse = `cycle − last_cycle`
for the same `(layer, expert)`). Byte-weighting by the format range in FACTS:69 (524,800…921,600 B per
expert) can inflate the worst layer's share by at most ~2× ⇒ **≤5.5%** (DERIVED), still far from the need.

**Arithmetic:** eliminating *every* miss of the heaviest layer removes at most 2.76% (≤5.5% byte-weighted) of
the read stream. 24.4 tok/s needs **≤185 MB/token, i.e. ÷2.56 bytes/token** (FACTS:33) — a **−61%** cut,
roughly **22×** (or ≥11× byte-weighted) the best single-layer upper bound. The max cycle's 2,536 pairs also
exceed the 2,362-slot arena (FACTS:53), so on the heaviest cycles even a perfect policy cannot hold one whole
cycle — another reason a per-layer slice cannot be decisive.

## 2. Attack the frame — what would have to be true, and which FACTS number forbids it
**A1 — misses must be concentrated.** False (§1): 48 layers within a 1.64× band of pair volume. A per-layer
strategy has ≤2.76% of the traffic to work on; a 2x needs −61%.

**A2 — a per-layer partition must not shrink the effective cache.** False. The shared pool beats per-block
allocation **53.0% vs 48.2%** hit (FACTS:93); a static partition is a smaller LRU by construction. Even an
*optimally* sized per-layer partition starts from a strict handicap relative to the shipped pool.

**A3 — the idea must not be dead.** Layer-aware eviction is killed twice (README:11 "no gain vs LRU in sim";
README:17 "LFU/hot-pin/layer-aware no better than LRU"), the per-layer-slots variant measured **+2.2% est and
failed the 5% gate** (README:40), and "miss-heavy layers = shipped slot table" is listed as a duplicate
kill (SIXTY_SHORTLIST:125). FACTS:115 adds layer-aware/Hawkeye to the consolidated dead list. No changed
condition: the trace I measured *is* the 10.7 GB config (FACTS:101) and still shows no dominant layer.

**A4 — replacement must be able to reach 24.4 at all.** It cannot: Belady at 2,362 slots = 74.2% hit →
≈254 MB/token → **≈19.7 tok/s** (FACTS:36-38). A per-layer policy is a strict subset of global policies, so
its ceiling is ≤19.7 even before the partition handicap of A2. FACTS:31-38 explicitly concludes 2x needs
cuts *beyond any replacement policy*. L44 is a replacement-flavoured lens, so it is structurally excluded.

## 3. The angle everyone missed — and why it still does not pay
There is a real, large per-layer pattern, but it is in **timing, not volume**: layers 15/31 (and 39-41) reuse
~55-62% of their experts from the previous cycle, while layers 0-2/22/38 reuse only 15-27% (§1, MEASURED).
Two consequences:

- The signal carries no information beyond "this expert was just used": adjacent-layer overlap is 0.99×
  chance, so it is not a cross-layer or layer-pair effect. Global LRU/LRFU already prices exactly that
  recency. Layer *identity* is nearly redundant with recency.
- The skew points the wrong way for allocation: the low-reuse layers are the ones that would need more
  slots, but their misses recur least, so protecting them is the same mistake the killed hot-pin idea made
  (README:17, FACTS:115). The high-reuse layers need few slots and already get them for free.

The only place a per-layer *index* could matter is as a stratification variable for another lens: if the
high-reuse layers' experts were also the ones most often served by the existing page cache, R6 should model
**f per layer** instead of globally (FACTS:147-148 names f as a top lever). But per-layer page-cache hits are
**NOT FOUND** — no data product records them, and FACTS:148 says SSD busy % and per-layer f are unmeasured.
That is a measurement gap for a different lens, not an L44 idea.

## 4. Data correction worth recording for other helpers
FACTS:101 describes `inverse` as "arena slot or kNoSlot". In the writer it is a route→tile-position
permutation: `r.inverse[route] = at` and `0xffffffff` marks an inactive row
(`wt-59-t4i/runtime/ops/MoeTrace.hpp:148-162`). The trace has **no residency field**; do not read hit/miss
off `inverse` (my first pass did and got a spurious 100% hit on live rows — discarded). All numbers above
use `selected` live rows only. Any helper deriving hit rates from this file needs a different source.

## 5. Cheapest offline test if the lens must be closed
From routes.jsonl, simulate LRU and Belady with per-layer quotas `C_L`, `Σ C_L = 2362`, over the 592 cycles;
compare hit rate to the shared-pool LRU baseline. Sabotage: set `C_L = 2362/48` (equal) and confirm any
"gain" disappears; set `C_L` random and confirm the score drops below the pool. **KILL gate: <+5% hit over
shared LRU at equal total slots** (the 5% bar used in README:40). I predict a negative result from
FACTS:93 and README:40, but this is the one test that would make "L44 dead at 10.7 GB" sabotage-backed.

**confidence: high** that L44 cannot contribute to 24.4 (≤2.76% traffic share, ≤19.7 global ceiling, 3
independent dead-list kills); **low** that even a +2% carry exists after the partition handicap.
