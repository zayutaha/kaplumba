# L01 / physicist — replacement policy at 2362 slots: bound derivation

Verdict: **L01 cannot reach 24.4 tok/s, even with a perfect oracle. Zero surviving ideas.** The bound is structural (capacity), not a policy shortfall. All numbers below are from FACTS.md (coordinator-checked), which LENSES.md:3 designates the only permitted gain-arithmetic base.

## 1. Bound: the most replacement can give (DERIVED from FACTS)

Calibrated speed relation: `ms/token = 14.76 + 0.142·MB/token` (FACTS.md:22,24; flags-ON marginal cost). Target 24.4 tok/s = 41.0 ms/token ⇒ **≤185 MB/token** (FACTS.md:31-33).

Convert a hit rate to bytes using FACTS shapes: routed 409/token (FACTS.md:15), avg read 2.405 MB (FACTS.md:70):
`MB/token = 409·(1−hit)·2.405`.

- Hit rate required to reach 185 MB/token = `1 − (185/2.405)/409` = **81.19 %** (DERIVED).
- Belady (perfect eviction) ceiling at THIS capacity = **74.2 %** hit (FACTS.md:37,92) ⇒ 409·0.258·2.405 = **253.8 MB/token** ⇒ 14.76+0.142·254 = 50.8 ms ⇒ **19.69 tok/s** (FACTS.md:37-38 gives 19.7, reproduces).
- Shortfall: required 81.19 % − Belady 74.2 % = **6.99 pt**. To reach 24.4 via replacement alone you would need an 81.2 % hit rate, but *no policy at 2362 slots can exceed 74.2 %*. Impossible by 7 pt, independent of policy.

So the hard ceiling for lens L01 = **19.7 tok/s**, which is 61 % of the 12.19→24.4 journey and leaves 4.7 tok/s unattained. Reaching 81 % hit would need a materially larger arena (LRU reaches ~81 % only at +2.3 GB, README.md:25 / R22 curve), which the ≤10.7 GB cap forbids.

Footnote — the optimistic model does not rescue it: under "perfect SSD overlap" the byte bar is ≤275 MB/token physical (FACTS.md:34), needing only 72.0 % hit, which Belady's 74.2 % would clear. But that requires *both* a perfect oracle *and* perfect overlap *and* treating logical bytes as physical — none of which the shipped config has; the calibrated relation is the one R2 must reproduce (spec.md:49).

## 2. Realisable part ≈ 0 (nothing worth building)

Even a fraction of the 19.7 ceiling is not reachable online. The 21.1 pt LRU→Belady gap at 2362 (FACTS.md:91) is almost entirely future knowledge:

- Horizon-limited Belady with H ≤ 24 blocks (half a cycle) = LRU exactly (53.0 %); H = 48 (one full cycle) = 56.8 % (FACTS.md:96-97). One cycle of perfect foresight captures only **17.9 %** of the gap → 424.9 MB/token → 14.76+0.142·425 = 75.1 ms → **13.32 tok/s**, i.e. **+1.13 tok/s** (DERIVED). That upper bound is itself unrealisable: it needs next-cycle routes at eviction time, which is not available online.
- The one implementable proxy for that foresight — draft-guided / 1-cycle retention — has an oracle ceiling of **+3.5 %**, below the +5 % gate (README.md:37; F8a-c.md:30; F8b.md:39, spec 27 C).
- Decisive empirical null: D30 raised console hit **+5 pt** but MB/token did not move (450→452) and tok/s was flat (FACTS.md:25; F8b.md:63 LRFU half-life flat, F8c.md:49 logistic scorer flat). With READ_CACHE=1 the OS page cache is a de-facto L2 (FACTS.md:87-88), so arena hit-rate gains are decoupled from the read bytes that cost time. **Raising hit rate does not pay at this config.**
- Every real policy class is already killed: LRFU/frequency/hot-pin/layer-aware (FACTS.md:115; F8a-a.md:23; F8a-b.md:22); Hawkeye +0.43/+0.51 pt over live baseline (F8b.md:61, spec 37); W-TinyLFU 71.4/48.3 % and reuse-EWMA 48.3 % *worse* than LRU 74.6 % held-out (F8b.md:62; F8c.md:50); prefill-topic prior worse (F8c.md:65); speculative admission isolation −3 to −13.5 % (FACTS.md:116; F8a-a.md:45).

Realisable L01 gain ≈ **0 to +0.1 tok/s** (inside the ±0.2–1.0 run spread, FACTS.md:12) — not a contributor to 2x.

## 3. Idea records

**Zero ideas.** LENSES.md:19 permits this. Reason: the capacity ceiling (74.2 % < 81.19 % required) proves no replacement policy can reach the target, the implementable share of even that ceiling is ≤+1.1 tok/s and needs unavailable next-cycle foresight, and the only measured hit-rate change at this config (D30, +5 pt) produced zero tok/s. Proposing a new eviction policy would be a re-proposal of a killed class (FACTS.md §Dead, F8a-c.md:11,21,49,61-65) without a changed condition.

Recommendation to coordinator: spend no kill/verification budget on L01. The bytes-per-token gap to 185 MB/token (472.6 → 185, a ÷2.56 cut) can only come from fewer bytes per *miss* / more committed tokens per byte (L03/L04/L10-L16) or overlap (L17-L24), not from which 2362 experts stay resident.

### Confidence
High in the bound (pure arithmetic on FACTS numbers, reproduces FACTS' own 19.7 figure); high in the realisable≈0 conclusion (D30 null + 7 independent policy kills).
