# L05 / contrarian — sub-expert granularity (gate/up/down split caching)

**Bottom line: the frame is broken, not just the idea.** L05 is filed under lens A ("more cache hits
from the same RAM"), but a "hit" in the calibrated model is a whole-expert read. Splitting gate/up/
down cannot change the hit count, cannot change bytes/token, and therefore cannot move tok/s at all.
I return **0 idea records** (the physicist reaches the same bound by a dominance proof —
`w1-L05-phys.md`; this report attacks the frame instead and finds the missed angle).

## 1. What must be true for L05 to contribute to 24.4 — all four fail

| # | Required premise | Killed by |
|---|---|---|
| M1 | An expert firing consumes only *some* of gate/up/down | `runtime/ops/MoE.cpp:160-169` runs fused gate+up then down on every firing; `runtime/metal/kernels/common/moe_expert_slab.h:89-91` indexes all planes from one `slots[expert]`. FACTS.md:68 confirms all three are 1,638,400-weight matrices. Co-access is perfect. |
| M2 | Finer slots add effective capacity (more hits per GB) | Arena is byte-fixed: 4.969 GB = 2362 × 2.006 MiB (FACTS.md:53). Splitting a 2.0 MB slot into three ~0.67 MB slots yields ~7100 pieces = the *same* expert-equivalents. Capacity in bytes is unchanged. |
| M3 | Hot pieces can be retained while cold pieces of the same expert are evicted | Needs M1. With perfect co-access there is no "cold piece" of a hot expert; LRFU orders the three planes identically. |
| M4 | Reading only a subset of pieces is exact | Non-goals (`spec.md:28-29`) forbid any approximation; the down projection is required to map back to hidden size. Reading fewer than all three changes the output. |

## 2. The FACTS numbers that make it impossible — equation-level kill

The calibrated model is `wall_cycle = G + B·(1−f)/R`, G = 32.73 ms, R = 4.84 GB/s, f = 0.30
(FACTS.md:131). L05 leaves B, f, R and G all unchanged (§1), so **Δwall_cycle = 0 exactly →
tok/s stays 12.19** (FACTS.md:14). The target needs 41.0 ms/token and ≤174–185 MB/token, a
÷2.56 cut of the 472.6 MB/token baseline (FACTS.md:31-34,144). L05 supplies **0 of the required
298.6 MB/token cut** (DERIVED). No combination of replacement policies changes this, because
B is set by miss bytes, and a miss still costs the whole expert.

A second hard wall: even a *perfect* replacement policy reaches only 74.2% hit at 2362 slots
(Belady, FACTS.md:36-38) → ≈19.7 tok/s. Any scheme whose break-even needs a hit rate above that
is impossible at this capacity; the "cache gate+up only" split needs ≥87.9%
(`w1-L05-phys.md:41-48`, DERIVED), i.e. more than oracle.

## 3. Generous bound on the only non-zero term (still irrelevant)

The sole non-zero term is byte-level packing integrality, which belongs to L06, not L05. The
largest piece is IQ4_NL down = 921,600 B = 0.0186% of the arena (`w1-L05-phys.md:26-28`, DERIVED).
Grant an *unsupported* 5% of arena recovered (~0.1 GB, GUESS; FACTS.md:10 says experts are already
PACKED): cache curve +2.3 GB → +29 hit-pt (README.md:25, FACTS via README.md:22) gives +1.26 pt
hit; demand bytes 409×0.48×2.0464 = 401.7 → 409×0.4674×2.0464 = 391.2 MB/token (DERIVED);
0.142 ms/MB × 10.6 = 1.51 ms/token → 12.45 tok/s. **+0.26 tok/s, ~2% of the +12.21 needed.**
Even a fantasy-size packing win cannot matter.

## 4. The angle everyone missed — it is already built and already measured neutral

Two forms of sub-expert granularity are **shipped**, so L05 is an implemented-and-killed idea,
not an untried one:

```text
shipped today        per-projection offsets in packed index (ExpertStore.cpp:308-310)
                     + gate/up fused, down separate (MoE.cpp:160-169)
                     + REUSE_DOWN, 1-layer partial (FACTS.md:10)
tested & neutral     SPLASH_DEMAND_PIECE_BYTES: 256/512 KiB read split — output hash identical,
                     median 14.3→14.3/14.0 ms, read timing flat (demand-pieces-ab.md:42-45)
```

The genuine residual angle is **overlap, not caching**: reading gate/up before down would let the
gate/up kernel start while down is still in flight. That would target h/R (the largest lever family,
FACTS.md:146), not B — but (a) the piece-split A/B split reads *without reordering* and measured
zero, (b) `o ≈ 0` today for structural reasons, the fixed 33 ms does not overlap reads
(FACTS.md:133), and (c) frame.py's h is explicitly **uncalibrated** (FACTS.md:136), so no such gain
could pass R2/R5 verification today. Reclassify this to lens C (L20/L22/L23) and first measure SSD
busy % with `SPLASH_EXPERT_SLOT_TRACE` (FACTS.md:148-149). **Do not book any gain for L05.**

## 5. Dead-list check

Closest kill: **D10 — cache per projection (down-only)**: ≥57% of expert bytes read vs 25% LRU /
12% Belady → 2.3–4.6× more reads (`SIXTY_SHORTLIST.md:122`, `w0-F8d-a.md:14`). Also the
demand-piece A/B above and D09 byte-weighted eviction (+1.07 hit-pt, below +5% gate). No changed
condition helps: the new FACTS numbers (52% hit, 472.6 MB/token, 2.0464 MB/expert) make a split
*worse* (fewer whole experts covered at equal bytes). Re-proposal would violate
FACTS.md:38-39 / WORKER-RULES rule 7. The 10.7 GB config is the same config D10 was killed in.

## 6. Cheapest offline test (to confirm the kill; needs no model)

Replay `69…/t3/oracle/routes.jsonl` with whole-expert cost 2,046,400 B versus independent
gate+up (1,211,200 B) / down (835,200 B) LRFU stacks at equal arena bytes; report full-hit count
and miss bytes. Predicted: split hits ≤ whole hits and miss bytes ≥ whole. **Sabotage check:** make
one piece free to cache; the comparison must flip, proving the replay can discriminate. This is a
KILL confirmation, not a proof of value — no unique idea survives it.

## IDEA RECORDS: 0

Reason: at perfect co-access and fixed byte budget, sub-expert granularity is byte- and hit-neutral
(§1–2); its only non-zero residue is packing (L06) or overlap (lens C), neither of which is L05 and
neither of which can be booked today (§3–4). The two realizable forms are already shipped and
measured neutral (§4) and D10 is already on the dead list (§5).
Confidence: **high** — algebraic dominance plus an already-run exact A/B with a null result.
