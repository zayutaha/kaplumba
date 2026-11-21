# L05 / physicist — sub-expert granularity (gate/up/down split caching)

**Bottom line: this lens has an upper bound of ZERO gain.** At fixed arena bytes, caching the three
projections separately cannot increase the hit rate and cannot reduce exact bytes/token. The only
sub-expert mechanism that ever paid off here is `REUSE_DOWN`, which is *compute*-side (already
shipped) and saves 0 SSD bytes. I return **0 idea records** and give the proof below so the kill is
auditable.

## 1. Bound proof (dominance argument, DERIVED)

FACTS.md:68 states an expert = gate + up + down, each 1,638,400 weights. Exactness forces all three
to be consumed on every use of an expert (`runtime/ops/MoE.cpp:160-169` runs gate+up then down;
`moe_expert_slab.h:89-91` indexes all planes from one `slots[expert]` entry). So the three pieces of
expert *i* have **identical access statistics** — the joint access event is degenerate.

Let budget B = 4738 MiB = 4,968,955,904 B (FACTS.md:53), per-expert cost `s_i = g_i+u_i+d_i`.

Take ANY per-projection resident set R with cost(R) ≤ B. Let S = {i : all three pieces of i ∈ R}.
Then cost(S) = Σ_{i∈S} s_i ≤ cost(R) ≤ B, and hits(S) = |S| = hits(R). **A whole-expert policy
weakly dominates every split policy at the same byte budget** — the split can never produce more
full hits. Since bytes/token = Σ_i p_i·(1−hit_i)·s_i and exactness forbids reading fewer than all
three pieces of a used expert, the split also cannot lower bytes/token. Upper bound on L05 gain:
**0 bytes/token → 0 ms/token → tok/s stays 12.19** (FACTS.md:14). The residual gap to 24.4
(FACTS.md:31-38) remains the full 12.21 tok/s.

The only non-zero term is knapsack integrality: finer pieces could shave at most the largest piece,
IQ4_NL down = 921,600 B (`w0-F5-b.md:15`), i.e. 921,600 / 4,968,955,904 = **0.0186%** of the arena
(DERIVED). That is below measurement noise and is really L06's padding problem, not L05.

## 2. Quantitative kill of each concrete split (DERIVED from cited MEASURED numbers)

From `w0-F5-b.md:15,17,30` (MEASURED GGUF header spans): gate/up avg = (20·524,800 +
17·627,200 + 10·704,000 + 1·870,400)/48 = **605,600 B each → gate+up 1,211,200 B**; down avg =
(39·921,600 + 9·460,800)/48 = **835,200 B**; total 2,046,400 B (exact match to `w0-F5-b.md:18`).
Today: 409 routed/token, hit 52% (FACTS.md:14) → whole-expert miss = 409·0.48·2,046,400 =
**401.7 MB/token demand** (DERIVED; the 472.6 total adds prefetch).

| split | bytes read per routed expert | vs whole-expert miss 982,272 B | verdict |
|---|---|---|---|
| down cached, gate+up always read | 1,211,200 B + down miss | **> 982,272 B at every hit rate** — strictly worse, no break-even exists | dead (this is D10) |
| gate+up cached, down always read | 835,200 B + (1−h)·1,211,200 | break-even needs **h ≥ 87.9%** (DERIVED: 1−[(0.48·2,046,400−835,200)/1,211,200]) | dead |
| two pools, half budget each | gate+up pool holds ≤ 1,991 experts (DERIVED: (B/2)/(1,211,200·1.03)) < 2,362 whole slots | fewer fully-covered experts than whole-expert at same B | dead |

The 87.9% gate+up target exceeds even oracle replacement at the *current* capacity: Belady@2362 =
74.2% (FACTS.md:36-38). The cache-size curve (+2.3 GB → 81%, +4.7 GB → 86%, `README.md:22`) puts
~3982 gate+up slots (DERIVED from B/(1,211,200·1.03)) at roughly 84% at best — still below 87.9%,
and the scheme puts down on the critical path every time, losing the shipped prefetch overlap
(FACTS.md:86-88). No exact path here.

## 3. Realisable part: already collected

- `SPLASH_LOOKAHEAD_REUSE_DOWN=1` (shipped, FACTS.md:10) skips the down projection the provisional
  chain already computed on resident tiles (`ExpertLookahead.hpp:147-154`;
  `spec/splash-lookahead-partial/implementation_notes.md:13-15`). It is a **compute** saving on
  weights already resident; it reads **0 fewer SSD bytes**. Its sibling chain costs ~25-27 ms/cycle
  of GPU and only partially pays back (`implementation_notes.md:6,12`).
- `SPLASH_DEMAND_PIECE_BYTES` (splitting demand reads into 512 KiB/256 KiB pieces) was A/B tested:
  exact (output hash identical) but **no speed gain and no read-latency change**
  (`spec/splash-sampled-tgs/evidence/demand-pieces-ab.md:42-45`). Read-side granularity is measured dead.

## 4. Dead-list check

Closest kill is **D10 — Cache per projection (down only)**: down-only reads ≥57% of expert bytes vs
25% LRU / 12% Belady → 2.3-4.6× more reads (`70-sixteen-at-10gb/ideas/SIXTY_LOG.md:95-101`,
confirmed `w0-F8d-a.md:14`). Also D09 byte-weighted eviction (+1.07 hit-pt, below +5% gate;
`SIXTY_LOG.md:87-93`) and the piece-split A/B above. **No changed condition invalidates these kills**:
the new FACTS numbers (52% hit, 472.6 MB/token, 2,046,400 B/expert) make the split *worse*, not
better. Re-proposal would violate FACTS.md:38-39 / WORKER-RULES rule 7.

## 5. Cheapest offline test (only if the coordinator distrusts the proof)

No model needed: replay `69…/t3/oracle/routes.jsonl` twice — once with whole-expert slot cost
2,046,400 B, once with piece costs 1,211,200 / 835,200 B and the three independent LRFU stacks — and
report full-hit count and bytes/token at equal arena bytes. The dominance proof predicts split hits
≤ whole hits; sabotage by making down free to cache should flip the comparison, confirming the test
can discriminate. Expected verdict: KILL. I did not propose this as an idea because it cannot change
the 0-byte bound.

## IDEA RECORDS: 0

Reason: L05 is a *granularity* lens, and for three projections that are always consumed together,
granularity is byte-neutral and hit-rate-dominance-negative at fixed memory (§1). Every concrete
variant is either strictly dominated or needs a hit rate above Belady at this capacity (§2), and the
only sub-expert trick with measured value is already shipped and is compute-, not byte-, saving (§3).
Confidence: **high** — the bound is an algebraic domination argument, not a simulation, and it agrees
with the existing D10 kill and the piece-split A/B.
