# L16 (contrarian) — drafter-side signals that predict cache-friendly cycles

Verdict up front: **L16 cannot contribute to 24.4 tok/s.** Its entire handle is the hit-rate term inside
bytes/cycle, and the *oracle* version of that handle is already measured at +3.5% (15 GB) / +3.8 hit-points
(10.7 GB), i.e. ~12.6–12.7 tok/s. Full future knowledge only reaches 19.0–19.7. The one variant not killed
is really L12 (reorder the proposal distribution), and the data needed to price it at 10.7 GB does not exist.

---

### IDEA L16-K — Retire L16 as a 2x lever (information-dominance kill)

- lens / stance: L16 / contrarian (kill the lens, redirect the slot to L33/L34 and to the h/R/f levers)
- mechanism: The lens assumes the drafter emits a cheap signal (logit margin, acceptance probability, ranked
  candidates) from which "this cycle will be cache-friendly" can be inferred, and that acting on that signal
  (retention, admission, prefetch depth) saves bytes. But the action is dominated by an oracle that is already
  on disk: draft-guided retention with *perfect next-cycle lookahead* gives +3.5% calibrated, and 70%-precision
  noise changes nothing because the ceiling itself is below the +5% gate
  (`spec/ideas-25tps/27-sim-row-ideas/implementation_notes.md:70-73`; `spec/ideas-25tps/README.md:37`).
  At 10.7 GB the corresponding oracle (Belady with a 1-cycle horizon) is 56.8% hit vs LRU 53.0%
  (FACTS.md:91,96) — +3.8 pt. Any drafter-side predictor is a strict sub-information of perfect future
  knowledge, so it cannot exceed this. Kill it rather than spend a live A/B on it.
- exact because: n/a — this is a kill, no engine change is proposed, so greedy tokens and the sampling
  distribution are untouched by construction. (Were it built, altering eviction/prefetch is exact *only* if
  it never changes which experts are read for a given token — which is why every past instance was tested
  for byte deltas, not output deltas.)
- memory delta: 0 MB. No arena, staging or page-cache change; total stays at the BASE 10.70 GB steady
  (FACTS.md:17).
- gain arithmetic (DERIVED, all from FACTS/27):
  - 10.7 GB oracle: hit 53.0% → 56.8%, so reads/token 409×0.470 = 192.2 → 409×0.432 = 176.7, Δ15.5 reads
    ×2.405 MB/read (FACTS.md:14,70) = **37 MB/token** saved. 472.6 → 435.6 MB/token.
  - FRAME (FACTS.md:131, `model/frame.py`): B = 0.4356×2.055 = 0.895 GB/cycle;
    wall = 32.73 + 0.895×0.699/4.84×1000 = 32.73+129.3 = 162.0 ms/cycle; ÷τ 2.055 = 78.8 ms/token
    → **12.7 tok/s** (BASE 12.19). Same ballpark as the measured +3.5% oracle.
  - Full future knowledge (Belady @2362, 74.2% hit) caps at 254 MB/token → 19.0–19.7 tok/s
    (FACTS.md:36-38,143). Needed for 24.4 is ≤185 MB/token (FACTS.md:33) or ≤174 in the h=0 frame
    (FACTS.md:144). L16's entire oracle is 37 MB/token = 20% of that cut, and it is an *upper* bound.
  - L16 touches none of the three levers FACTS.md:146-147 names (hide fixed G, raise R, raise f); f is
    already 0.301 and unused prefetch is 12.4% (FACTS.md:13,24).
- dead-list check: closest = draft-guided retention (README.md:37; 27 notes:70-73), margin-aware overprefetch
  (README.md:13: misses do correlate with margin — 61% wrong at margin<0.01 vs 11% at ≥0.3 — but +20% bytes
  and no tok/s), logistic prefetch scorer (F8a-a:99: precision .63→.73, tg/s flat), cold-score predictor
  (F8e-a:5: pred-on 9.4 vs pred-off 9.8, unused prefetch 1.89→3.73 GB), D30 (72 tasks.md:30-33: hit +5 pt,
  reads −10%, tok/s 9.095 vs 9.055). **Changed condition since the kills?** None that helps: the arena is
  *smaller* at 10.7 GB, so the capacity cliff (~2064 distinct pairs, FACTS.md:92) is closer and the
  next-cycle oracle is smaller than at 15 GB, not larger.
- cheapest offline test: one Python pass over `69…/t3/oracle/routes.jsonl` (592 cycles × 48 layers,
  FACTS.md:101-103): (a) replay LRU at 2362 slots, (b) replay oracle-with-1-cycle-future, (c) train the
  best predictor from *past* cycles only. Sabotage: permute the drafter-side signal; if the predictor's hit
  is unchanged, the signal carries no information. If oracle ≤57% hit and past-only ≤53%, L16 is formally
  dominated and closed. No model load, <1 min.
- confidence: **high** — two independent oracles (27 sim, 69 10.7 GB sim) and ≥4 live kills all put the
  ceiling near +4%, while 2x needs +100%.

---

### IDEA L16→L12 — The one un-killed drafter-side angle is proposal control, and its price cannot be paid offline

- lens / stance: L16 / contrarian (the "angle everyone missed": reframe the lens as *changing q*, not
  *predicting hits*; then show it is unpriceable and still bounded)
- mechanism: The only drafter-side signal that can change bytes without being dominated by Belady is the
  candidate list itself: at verify time, prefer the highest-probability candidate whose expert union is
  already resident, using the arena inverse-slots bitmap that the engine already has. Speculative sampling
  is exact for any proposal q, so this never changes the target distribution. This is L12's mechanism, not
  eviction prediction — L16 as literally posed is empty. The optimistic premise: 87.1% of demand misses in
  the old replay were on experts used *only by draft rows*
  (`spec/ideas-25tps/32-agy-r42-verify/implementation_notes.md:9-13`; F8a-a:91). The same note records why
  it was a NO-GO: no candidate logits/margins, no per-draft accept flags, no decision-point residency, and a
  5.8× scale mismatch (1,035 MB/cycle in that trace vs 179 MB/cycle in production). Today
  `draft_reference.bin` supplies raw logits + q and `cycles.jsonl` supplies accept flags, but both are @15 GB
  (FACTS.md:104-107), while `routes.jsonl` is @10.7 GB and has no candidate logits (FACTS.md:101-103).
  **The join does not exist**, so this cannot enter a *verified* plan.
- exact because: speculative-sampling acceptance `u·q < p` with residual resampling is exact for any q
  (FACTS.md:77-79), so reordering ranked candidates by residency preserves the sampling distribution;
  greedy (temperature 0) still picks the argmax and is byte-identical. The caveat is speed, not exactness:
  proposing a lower-probability candidate lowers τ, and rejecting rows whose experts were *not* read is
  impossible without losing exactness — experts are read as the union over verified rows (FACTS.md:79).
- memory delta: 0 MB (reuse the existing arena inverse-slot table and the drafter's already-computed
  candidate logits, which are in the fixed 0.523 GB drafter budget, FACTS.md:56). Total stays ≤10.7 GB.
- gain arithmetic (DERIVED/GUESS — optimistic upper bound, deliberately over-generous):
  - Demand bytes/token = 267.26e9/1377 = **194.1 MB/token** (FACTS.md:13). Apply the 87.1% draft-only share:
    194.1×0.871 = **169 MB/token** removed → 472.6−169 = 303.6 MB/token.
  - FRAME: B = 0.3036×2.055 = 0.624 GB/cycle; wall = 32.73+0.624×0.699/4.84×1000 = 32.73+90.1 =
    122.8 ms/cycle; ÷2.055 = 59.8 ms/token → **16.7 tok/s**. Even at the best measured τ 2.38
    (FACTS.md:28) this is ~19 tok/s. Still <24.4.
  - Two reasons the real number is lower: (i) τ falls when you demote the top candidate — measured extra-row
    arithmetic is +21 ms/cycle for +0.12 tokens/cycle (32 notes:21-24), so demotion is not free; (ii) draft-row
    experts are reused in later cycles, and refusing to cache them cost −7 to −11 hit points in spec 27 B
    (27 notes:68-69). The 87.1% is a *relative* share from a trace whose absolute bytes are 5.8× production.
- dead-list check: closest = 32-V2 "reroute drafts to resident experts" **NO-GO** (F8a-a:91, 32 notes:9-13)
  and 67 "rescore candidates by shared expert reads" **PARTIAL**, oracle 87% of draft-only misses at zero
  acceptance cost (F8c-c:8). Claimed changed condition: `draft_reference.bin` now contains the candidate
  logits that were "missing from every trace found" in 32-V2. Why the kill still stands: that file is @15 GB
  and cannot be keyed to the @10.7 GB inverse-slots in `routes.jsonl`; no dataset has all three fields at the
  shipped config (NOT FOUND). Re-proposal is therefore blocked by R5/offline-proof, not resurrected.
- cheapest offline test: (a) on `routes.jsonl` @10.7 GB, count the fraction of *non-anchor* row expert unions
  fully resident at decision point — the maximum "free reroute" opportunity; (b) join with
  `draft_reference.bin` @15 GB conditional acceptance rates (90/61/35/15/7/3/3%, 27 notes:82-84) only as a
  labelled GUESS, never as a verified gain; (c) sabotage by replacing the residency bitmap with a random one
  and confirm the opportunity count collapses. A real price needs a new 10.7 GB capture with candidate
  logits + accept flags + decision-point inverse slots — **not obtainable offline in the planning phase**.
- confidence: **low** for the mechanism ever paying; **high** that it cannot be a verified 24.4 path here.

---

### What 2x actually needs (contrarian summary to the coordinator)

```text
L16's only handle:   hit%  → 37 MB/token (oracle)  → 12.7 tok/s   ✗
Full future:         Belady → 254 MB/token        → 19.0 tok/s   ✗
Proposal control:    +87.1% draft-only misses (zero-acceptance-cost GUESS) → 16.7 tok/s ✗

24.4 needs:          ≤185 MB/token (h=0) ... or h=1 + R=6.69 −12.4% bytes → 23.1  ← closest stack
                     (FACTS.md:33,142,144)
```

Drop L16 from the survivor list. Spend the slot on the three levers FACTS.md:146-147 actually names
(SSD busy during fixed work, effective R, larger page-cache-served fraction without growing Cached Files),
plus the 12.4% unused-prefetch waste — none of which any drafter-side cache predictor affects.
