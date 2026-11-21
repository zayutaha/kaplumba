# L42 — Multi-turn & time locality — contrarian report (w1-L42-cont)

Bottom line: **0 survivors.** L42 is a *replacement/prefetch* lever, and the hard ceiling on every such
lever is already on the fact sheet: Belady @2362 = 74.2% hit → ≈19.7 tok/s (FACTS.md:36-38). That is 19%
below the 24.4 target even with *perfect* future knowledge, which no time-locality signal can exceed.
I could not construct an L42 mechanism that touches any lever besides hit rate, and hit rate alone cannot
reach 2x. Two strongest-form idea records are given below so the coordinator can close the lens with
numbers rather than leave it open.

## The frame attacks

1. **The killer number.** 24.4 tok/s needs ≤185 MB/token at BASE effective cost (FACTS.md:33). The best
   *any* reuse policy can do at 2362 slots is Belady's 74.2% hit, which lands at ≈254 MB/token and
   **19.7 tok/s** (FACTS.md:36-38). To close the remaining (254−185)/254 = 27% you must cut bytes per
   miss / raise τ / change effective capacity — all outside L42. Time locality is a *subset* of the future
   Belady already sees, so it is mathematically capped at 19.7. (DERIVED from FACTS.md:33,36-38.)
2. **Think time is not in the metric.** tok/s is decode wall only (81.85 ms/token, FACTS.md:14).
   Inter-turn gaps are outside it, so "prefetch during user think time" can only change arena state at
   reply start — i.e. it is cross-turn replacement again, bounded by (1).
3. **Missed angle — the lens's premise is inverted.** Everyone assumed turns start *cold* (hence
   idle-turn-prefetch / refill-between-turns). The trace says the opposite: the first 3 cycles of a turn
   run at **60.4% hit**, vs **36.6%** for the rest of the turn (MEASURED, routes.jsonl, see Methods).
   The cache is already warm at reply start and *decays* within ~3 cycles. The opportunity everyone
   looked for (warming a cold start) does not exist; the only remaining opportunity is stopping the
   within-turn decay, which is replacement, capped by (1).
4. **The reuse horizon is already covered.** 76.5% of (layer,expert) reuses occur at Δ=1 cycle, 98.7%
   within one full 48-layer traversal (MEASURED). Δ=1 is exactly what the shipped 1-layer lookahead +
   EARLY_AHEAD + PREFETCH_LIMIT 10 already read ahead (FACTS.md:10,80). What remains is the multi-cycle
   tail, and horizon-limited Belady H≤24 = LRU exactly, H=48 = 56.8% (FACTS.md:96) — i.e. the tail is not
   reachable by any realisable temporal policy.

---

### IDEA A — Cross-turn affinity pinning to close the Belady gap
- lens / stance: L42 / contrarian (strongest-form version, killed by ceiling arithmetic)
- mechanism: At reply start, build a 48×512 per-layer touch bitmap from the previous turn's routes; pin
  the recurring (layer,expert) pairs into the 2362-slot arena and exempt them from LRFU decay, evicting
  cold slots. Reads/repack/combine order unchanged. Data: `routes.jsonl` touch sets; ~24 KiB bitmap.
- exact because: pinning changes only *which* experts are resident. Any resident expert is read, repacked
  and combined in the same order, so the MoE output is bitwise identical; greedy tokens and the sampled
  distribution are unchanged.
- memory delta: 0 MB steady (reuses the existing 4738 MiB arena + ~24 KiB bitmap). Total stays ≤10.7 GB.
- gain arithmetic: absolute ceiling = Belady. BASE 472.6 MB/token, hit 52% (FACTS.md:14). Belady 74.2%
  → reads/token 409×0.258 = 105.5 vs 196.5 → ≈254 MB/token → 14.76 + 0.142×254 = 50.8 ms →
  **19.7 tok/s** (FACTS.md:36-38) — 19% short of 24.4 even at 100% of the gap. Realisable share is a
  fraction: cross-turn set overlap is 65–75% Jaccard between consecutive real turns (MEASURED) but is
  dominated by "each turn touches ~60% of all 24,576 pairs", not by a small stable hot set; and hot-pins
  *lose* 7.5 pt in sim. Net realistic ≈0. (Ceiling DERIVED; fraction GUESS, bounded above by 74.2%.)
- dead-list check: closest = "idle-turn-prefetch / hot pins lose 7.5 pt" (README.md:14,
  SIXTY_SHORTLIST.md:14) and "D27 persist hot set" duplicate-kill (SIXTY_SHORTLIST.md:126); replacement
  family LRFU/frequency/hot-pin/layer-aware all dead (FACTS.md:115). Changed condition since kill: **none**
  — same 2362-slot arena and same routes on disk. Killed.
- cheapest offline test: simulate a 2362-slot arena over routes.jsonl with "pin previous-turn top-K per
  layer" vs LRFU. Analytical kill first: pinned hit cannot exceed Belady 74.2% (FACTS.md:36), and 74.2%
  → 19.7 tok/s, so no simulation outcome can reach 24.4. No model load needed.
- confidence: **high** — hard ceiling at 19.7 tok/s, 19% below target; no measurable path to 24.4.

### IDEA B — Prefill the next turn's hot set during user think time
- lens / stance: L42 / contrarian (killed by false premise + tiny reachable window)
- mechanism: During the 3–5 s inter-turn gap, issue `pread`s for experts predicted from the last turn's
  touch set / the incoming prompt's token IDs, so they are resident when token 1 is routed at reply start.
  Reuses the existing staging lane (0.220 GB) and the READ_CACHE fd.
- exact because: prefetch only populates the cache before demand; it never changes which experts are read
  for a given route or the combine order. Output is identical.
- memory delta: 0 MB steady (transient staging already budgeted). Total stays ≤10.7 GB.
- gain arithmetic: think time is outside decode wall, so the only reachable window is turn start. Measured:
  first 3 cycles of a turn already at 60.4% hit vs 36.6% steady (Methods) — the cache is already warm, so
  the premise "cold start needs warming" is false. Even making those 3 cycles perfect: +39.6 pt on 3/150
  cycles = +0.79 pt overall hit → Δreads = 409×0.0079 = 3.2 fewer reads/token (−1.7% of 196.5) →
  −8.1 MB/token → 0.142×8.1 = 1.15 ms/token → 12.19 → ≈12.36 tok/s (**+1.4%**, DERIVED). Prefetch is
  already over-producing: unused prefetch = 12.4% of all reads (FACTS.md:13). Far below 2x.
- dead-list check: idle-turn-prefetch 14 (README.md:14, SIXTY_SHORTLIST.md:14), token-table-prefetch 11
  (README.md:15), shadow-routing-prefetch 05 (README.md:8), D30 PLE prefetch hit +5 pt / tok/s flat
  (FACTS.md:114, 72 tasks T07:30-33); "prediction exhausted: 05/09/11/14/36/38/39/46 flat or negative
  live" (67 spec:19). Changed condition: **none**. Killed.
- cheapest offline test: on routes.jsonl, recompute first-3-of-turn hit under a "perfect carry-over"
  oracle (all prior-turn experts resident). If the resulting hit ≤74.2% Belady bound, the 19.7 tok/s
  ceiling already kills it; record the delta to confirm <2%. No model load needed.
- confidence: **high** — premise falsified by the data (turns start warm, not cold); reachable gain <2%.

---

## Bottom line for the coordinator
Close L42 with **0 survivors**. Its two operational forms (cross-turn pinning, think-time prefetch) are
already shipped or already dead, and its theoretical form is dominated by the Belady ceiling at 19.7
tok/s. The one genuinely new finding worth recording is the inverted premise: **turns start warm and decay
(60.4% → 36.6% hit in the first ~3 cycles)**, so "refill between turns" is solving a non-problem. Any L42
gain that stops the decay is a replacement gain and must be counted against the 19.7 ceiling, not added
on top of it.

## Methods / provenance (all numbers MEASURED from one script over the saved trace unless noted)
- Source: `spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` (81 MB, streamed line by
  line; `begin`/`end` records excluded). 28,416 decode route records = 592 cycles × 48 layers; `number//48`
  = cycle, `block` = layer; sentinel 512 (shared expert) excluded from "routed" counts.
- kNoSlot = 4294967295 (2^32−1); resident = `inverse != kNoSlot`.
- Measured: routed uses 2,273,280; resident 842,880 = **37.08% hit**. NOTE this trace's absolute hit differs
  from BASE's 52% (FACTS.md:14) — different trace/config; use the *ratios and distances*, not the absolute.
- Measured: distinct (layer,expert) per cycle median **2085** (min 1409, max 2764), corroborating the
  FACTS capacity cliff ~2064 (FACTS.md:92) — the arena (2362 slots) sits only ~277 slots above the cliff,
  which is why reuse exploitation is so sensitive and why 77% of misses are for experts used ≤1 cycle ago.
- Measured: reuse distance of consecutive (layer,expert) appearances: Δ≤1 **76.48%**, Δ≤2 82.09%,
  Δ≤5 88.79%, Δ≤48 **98.72%**; median 1, p90 6 (n=2,253,495). Misses whose last use was ≤1 cycle ago:
  **76.92%**; ≤2: 82.47%; ≤48: 98.95%.
- Measured: turn boundaries = inter-cycle gaps >1000 ms (gaps at cycle idx 0,1,151,307,435); four real
  turns = cycles 2..151, 152..307, 308..435, 436..591 (150/156/128/156 cycles). "First 3" = first three
  cycles of each real turn (n=12): **60.42%** hit; "rest" (n=578): **36.61%**.
- Measured: consecutive-real-turn (layer,expert) set Jaccard = 75.2%, 65.4%, 70.5% — but each turn touches
  ~14,600/24,576 pairs, so overlap is dominated by coverage, not by a small stable hot set.
- All money arithmetic uses the adopted calibrated model `wall = 14.76 + 0.142·MB_per_token` and τ=2.055
  from FACTS.md:24,33,36-38. Labels: MEASURED (trace script), DERIVED (arithmetic above), GUESS (explicitly
  flagged where a realisable share of the Belady gap is assumed).
