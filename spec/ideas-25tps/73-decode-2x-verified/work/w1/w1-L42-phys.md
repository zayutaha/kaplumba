# w1-L42-phys — L42 (multi-turn & time locality), physicist stance

Read-only. Sources: `73…/FACTS.md`, `73…/spec.md`, `WORKER-RULES.md`, dead-list files (`ideas-25tps/README.md`,
`70…/SIXTY_SHORTLIST.md`, `72…/tasks.md`, `w0-F8*`). No model, no build, no file written except this report.

**Verdict: 0 ideas survive.** L42 is a hit-rate lever, and its absolute ceiling (perfect future knowledge of every
reuse, across all cycles and replies) is 19.0–19.7 tok/s — 4.7 tok/s below the 24.4 target. The realisable part,
after the reuse-distance structure and the 10.7 GB cross-turn measurements are applied, is ≤+0.4 tok/s (inside
measurement spread). The two strongest-form records below are given only to close the lens with numbers.

---

## BOUND 1 — Absolute ceiling of the lens (DERIVED from FACTS)

- Today: 472.6 MB/token, hit 52.0%, τ=2.055, 12.19 tok/s (`FACTS.md:14-15`).
- 24.4 tok/s = 41.0 ms/token → with the calibrated flags-ON relation (14.76 + 0.142·MB) **≤185 MB/token**
  (`FACTS.md:20-24,32-33`).
- Bytes ≈ 409 routed/token × (1−h) × 2.405 MB/average-read (`FACTS.md:14,70`). Required hit for 185 MB/token:
  185/(409×2.405) = **81.2%** (DERIVED).
- Best possible at 2362 slots is Belady (perfect oracle over the whole trace): 74.2% hit →
  409×0.258×2.405 = **254 MB/token** → **19.0–19.7 tok/s** (`FACTS.md:36-38,143`, ✔ matches 254).
- **Deficit that L42 cannot close:** 81.2−74.2 = **7.0 percentage points of hit** = 69 MB/token =
  69×0.142 = **9.8 ms/token** = **4.7 tok/s short**. Time-locality knowledge is a *subset* of the future
  Belady already sees, so no reuse policy can exceed 19.7 tok/s by construction. (DERIVED; frame cross-check
  `FACTS.md:143` "Belady alone: 19.0".)

## BOUND 2 — Why the oracle is causally unreachable: the reuse-distance structure

This is the physical reason the ceiling is a ceiling, and the one part of the bound not yet in the L42 reports:

- At 2362 slots, one decode cycle = 2,080 expert accesses. Reuse gaps are **p25 2,068 / median 2,293 /
  p75 8,535 accesses** (MEASURED in the 10.7 GB cache simulator, `69-ten-gb-no-loss/research-agents/
  implementation_notes.md:19-21`). Derived: the arena (2,362 slots) holds ≈2,362/2,080 = **1.14 cycles** of
  working set. The median reuse already spans a cycle boundary; the upper quartile spans ≈4.1 cycles.
- Source conclusion (`…research-agents/implementation_notes.md:20-21`): closing the LRU→Belady gap needs
  **~5–7 cycles of lookahead**; the engine has one block (`FACTS.md:80`, 1-layer lookahead). Holding 5–7 cycles
  would mean 10,400–14,560 slots × 2.006 MB/slot (`FACTS.md:53`) = **≈21–29 GB** of arena — larger than the
  24 GiB machine and ~2–3× the 10.7 GB cap. (DERIVED.) Capacity, not policy, is the binding constraint.
- Horizon-limited Belady at 2362 slots confirms it: H≤24 blocks = LRU exactly (53.0%); H=48 (one whole cycle)
  = **56.8%** (`FACTS.md:96`). Perfect one-cycle foresight therefore buys at most +3.8 pt →
  409×0.432×2.405 = **425 MB/token** → 14.76+0.142×425 = 75.1 ms → **13.3 tok/s (+1.1)** (DERIVED) —
  and that is an oracle, not a policy.
- The realisable fraction of even that +1.1 is ~0: at 87 slots a real one-cycle predictor already scores 80.5
  vs the perfect one-cycle oracle's 80.9 (`47-cache-99-bound/spec.md:37`), yet live next-layer prediction
  (D30) bought hit +5 pt with **tok/s flat** (`72-sixteen-live-tests/tasks.md:30-33`); and every causal policy
  tried at 2362 slots (decayed LFU 17–22%, 2Q 18–31%, router-score victim 52.2–52.9%,
  frequency-among-oldest-8 53.22% = +0.18 pt noise, multi-row pinning 52.9–53.2%, per-block caps 49.5–53.0%)
  failed to close the 21-point gap (`69…/research-agents/implementation_notes.md:16-25`).

## BOUND 3 — The cross-reply (multi-turn) slice specifically

- Static top-2362 experts by full-trace frequency scores only **45.6%** hit, below LRU's 53.0%: the hot set
  **drifts**, so persisting a prior reply's hot set is net negative (`69…/research-agents/implementation_notes.md:21-22`;
  same at 93 slots: hot-pin −7.5 pt, LFU worse, `17-cache-policy-simulator/implementation_notes.md:30-31`).
- Direct 10.7 GB measurement: `SPLASH_PREFILL_PROTECT_DECODE=16` gave **first-64 hit ≤2 pt, tok/s 8.65 vs 8.80
  (−0.15, inside spread), TTFT +12.7%/+10.5%** (`70…/ideas/SIXTY_LOG.md:455-460`; also `w0-F8b-b.md:9`).
  Even if all prefill pollution were free, the ceiling from ≤2 pt is 409×0.02×2.405 = 19.7 MB/token →
  **+0.24 tok/s** (DERIVED) — and the live result was negative.
- D27 persist-hot-set: warmed-at-demand delta **0**, no serialized LRFU state, all reads F_NOCACHE
  (`SIXTY_LOG.md:249-255`). D23 lend-scratch: +0.39 tok/s, **inside spread**, cache grows then shrinks every
  turn so the benefit never sustains (`72…/tasks.md:17-19`). Idle-turn pins lose 7.5 pt in sim
  (`README.md:14`). Cross-turn restore (45b) was never built because its R0 gate failed (`w0-F8b-b.md:10`).
- **Realisable cross-reply gain ∈ [−0.15, +0.4] tok/s**, i.e. within the ±0.2–1.0 cross-run spread
  (`FACTS.md:12`). That is ≤3% of today's 12.19 and ~2% of the required +12.2 tok/s.

**Physicist bottom line:** the lens's *ideal-gas* bound is 19.0–19.7 tok/s (1.56–1.62×); its *reallisable* part
is ≤+0.4 tok/s. L42 contributes essentially zero to the 2x gap. The 2x must come from τ/bytes-per-miss/effective
capacity (`FACTS.md:33,144-147`), not from when an expert was last used.

---

### IDEA Oracle next-cycle reuse (upper bound only — REJECTED)
- lens / stance: L42 / physicist — the ideal-gas limit of time locality, stated as an idea so the ceiling is explicit.
- mechanism: at each cycle boundary, know the exact (layer,expert) set the next cycle will route, and pin those
  ≈2,080 accesses into the 2,362-slot shared arena; evict everything else. No weight, quantisation, routing or
  verify change. This is H=48 horizon-limited Belady (`FACTS.md:96`).
- exact because: only the eviction order changes; every expert weight read and every acceptance test is unchanged.
- memory delta: 0 MB (same arena).
- gain arithmetic: H=48 → 56.8% hit (`FACTS.md:96`) → 425 MB/token → 14.76+0.142×425 = 75.1 ms → 13.3 tok/s,
  +1.1 (DERIVED). Whole-trace oracle → 74.2% → 254 MB/token → 19.0–19.7 tok/s, still −4.7 short (DERIVED from
  `FACTS.md:33,36-38`).
- dead-list check: horizon-limited Belady = LRU at H≤24 and 56.8% at H=48 (`FACTS.md:96`); 47 horizon test
  H=1/8/inf = 80.9/84.2/87.0 with real predictor 80.9 (`47-cache-99-bound/spec.md:37`). Changed condition: none —
  bounded by information, not implementation.
- cheapest offline test: replay `69…/t3/oracle/routes.jsonl` with horizon-limited Belady at H=48 and H=336
  (7 cycles), 2362 slots, feed 254/425 MB/token into `model/speed_model.py`; sabotage by inverting the eviction
  order (method: `17-cache-policy-simulator/implementation_notes.md:34`). The H=48 number is already on record.
- confidence: **high** — arithmetic ceiling; unrealisable causally (5–7-cycle lookahead needed, ~21–29 GB arena).

### IDEA Turn-boundary working-set restore (realisable candidate — REJECTED)
- lens / stance: L42 / physicist — the largest *causal* slice: snapshot the reply's resident set at the turn
  boundary and restore it before the next reply's first decode cycles (the "prefill gap" variant of L07/L42-inte).
- mechanism: copy the 4.7 GB arena slot-index map (not weights) at reply end; after the next prefill, re-claim
  those slots first. Exact because only eviction order changes; memory delta 0 MB if no byte copy is kept — a byte
  copy of 4.7 GB is forbidden by the ≤10.7 GB cap and the no-hidden-cache rule (`spec.md:31-32`).
- exact because: only which resident expert gets evicted changes; all reads, weights, and sampling stay identical.
- memory delta: 0 MB (index map only); byte-snapshot variant is illegal under `spec.md:31-32`.
- gain arithmetic: ceiling from the measured first-64 hit ≤2 pt (`SIXTY_LOG.md:455-460`) is 19.7 MB/token →
  +0.24 tok/s (DERIVED); live protect measured −0.15 tok/s with TTFT +12.7%. D23's closest already-measured
  variant was +0.39 tok/s, inside spread (`72…/tasks.md:17-19`).
- dead-list check: 45(a) protect (KILL, above), 45(b) idle restore (never built, R0 gate failed,
  `w0-F8b-b.md:10`), D27 persist hot set (KILL, `SIXTY_LOG.md:249-255`), idea 14 idle-turn-prefetch (KILL,
  `README.md:14`). Changed condition: none — same 10.7 GB shared arena, same 4-turn tg4 workload.
- cheapest offline test: on `routes.jsonl`, compute first-64-token hit after each turn boundary with and without
  snapshot restore; KILL without a live run if <2 pt (already measured).
- confidence: **high** that it cannot reach 24.4; ceiling +0.24 tok/s < +3% keep bar.

## Pointer for the coordinator
Do not budget any of the 2x to L42. If a cross-turn mechanism is kept at all, treat it as a ≤+0.2 tok/s exact
stackable, not part of the gain arithmetic; the binding levers (`FACTS.md:144-147`) are overlap/SSD rate (C/D),
bytes-per-miss (A/E) and τ (B), with capacity the one lever the cache-policy agents say actually moves hit rate
(`69…/research-agents/implementation_notes.md:25`).
