# L16 — drafter-side signals that predict cache-friendly cycles, physicist stance

**Verdict:** bounded out for 2x. L16 owns only two variables — verify width (τ) and which rows'
bytes get paid — and both are independently capped. Even the *unreachable idealisation* (max
measured τ with every drafted token's experts resident, zero added GPU verify cost) lands at
**23.6–24.7 tok/s**, i.e. on the 24.4 line, not beyond it. The realisable part is ≤ **+1–3%**
(~12.3–12.6 tok/s), and it needs a new cost feature in a cost model that is already fitted online.

## BOUND — the most this lens can give, from FACTS numbers

Speed law (FACTS.md:128-135,144-145): `wall_cycle = G + τ·b·(1−f)/R`, `G=32.73 ms/cycle`,
`R=4840 MB/s`, `f=0.301` ⇒ **0.14442 ms/MB** (DERIVED; FACTS.md:24 reports 0.142 flags-ON).
BASE: `b=472.6 MB/token`, `τ=2.055` (FACTS.md:14-15) ⇒ `B=971.2 MB/cycle`,
`wall=173.0 ms`, **11.88 tok/s** (DERIVED; 12.19 MEASURED, FACTS.md:12 — 2.6% model bias).

- **Bound 1 — τ ceiling (width lever).** Every τ lever is capped by measured drafting: the widest
  verified config ever run gives τ=2.38 (7.97 rows/cycle, **MEASURED**, FACTS.md:28). Holding
  `B` fixed at BASE (best case: added tokens byte-free), 2.38/2.055 = +15.8% ⇒ **13.76 tok/s**
  (DERIVED), **14.12** after correcting the 2.6% model bias. To hit 24.4 at BASE bytes needs
  τ=4.22 (DERIVED), which equals the *theoretical* 7-position accept-everything τ=1+Σ₀.₈₀₅ⁱ=4.22
  (DERIVED) but is **2.05× the best ever measured**; positions 5–7 are never live-verified
  (FACTS.md:104-105). So no width/signal scheme closes the τ gap.
- **Bound 2 — byte floor (row-selection lever).** The one always-committed token's own expert
  misses are mandatory: `b=472.6 MB/cycle` (DERIVED, = one token's MB/token at FACTS.md:14).
  With τ unchanged: `wall=100.98 ms` ⇒ **20.35 tok/s** (DERIVED; 20.88 bias-corrected).
- **Bound 3 — combined idealisation.** τ=2.38 *and* all drafted experts free ⇒ `wall=100.98 ms`
  ⇒ **23.57 tok/s** (DERIVED; 24.18 bias-corrected; 24.74 if anchored on the measured
  168.2 ms/cycle instead of the frame fit). This idealisation is physically impossible: it
  simultaneously assumes the killed D25 route head (SIXTY_LOG.md:232-238), no per-row GPU cost
  in `G`, and that widening does not create misses — contradicted by D15 (union 21.8→45.5,
  2.09× for 2→8 rows, ~8 *new* cold experts per added row, overlap ~2/10; SIXTY_LOG.md:131-135).
  **Therefore L16 alone cannot reach 24.4.**
- **Why "predict a friendly cycle then widen" is self-defeating.** Friendliness is a property of
  the *current* row set. Adding rows imports mostly cold experts (D15 above), so the act of
  exploiting the prediction destroys the condition that made it valuable. The only way round is
  to pick rows whose experts are *already* resident — which needs route knowledge at proposal
  time, i.e. D25 (killed) or the ≤3-layer token table (L12-phys.md:22-35, ≤6.5% of bytes).

## What is actually still open

The acceptance half of the verifier **already consumes a drafter-side signal**:
`logit(p) = slope·logit(confidence) + intercepts[position]`, confidence = largest draft-row
probability (`VerifyBudget.hpp:5-13`, `VerifyBudget.cpp:126-132`). The cost half does **not**:
`costs[R]` is a row-count shape `a+b·R`, fitted online with decay 0.97
(`VerifyBudget.hpp:18-24,136-144`; `w0-F6-a.md:26`). `sequentialRows` compares acceptance
survival against the cost ratio (`VerifyBudget.hpp:136-138`). So the only unoccupied slot is a
**cache/miss-cost feature in the cost table** — a genuinely different quantity from confidence
(high-confidence tokens are not the ones whose experts are resident). The 10.7 GB
`routes.jsonl` plus the drafter features now on disk make that feature measurable offline for
the first time.

### IDEA A — Drafter-derived miss-cost feature in the adaptive verify budget
- **lens / stance:** L16 / physicist (bounded candidate; expected KILL as a 2x path).
- **mechanism:** Add one feature to `VerifyBudget::costs[R]`: a per-cycle estimate of marginal
  cold-expert bytes per added row, regressed from the drafter's already-computed 5-layer bf16
  features / DFlash confidence-entropy (`draft-proofreader/` set, FACTS.md:104-105) so it costs
  no extra cycle time (drafter runs during SSD-bound phases). The estimate is available before
  `sequentialRows` (`VerifyBudget.hpp:126-138`) chooses R, so the survival-vs-cost threshold
  becomes cache-aware. Cap stays `kSampledMaxRows=4` (`VerifyBudget.hpp:77`). No retrain, no new
  resident weights.
- **exact because:** R changes only how many candidate rows the exact sampler processes;
  single-candidate `u·q < p` with residual resampling and the all-accepted bonus-row rule
  (FACTS.md:77-78) are untouched, `p` is untouched, expert quantisation is untouched, and every
  expert of every verified row is still read. Greedy tokens and the sampled distribution are
  unchanged.
- **memory delta:** 0 MB steady (reuses in-RAM drafter features; one float/cycle). Total stays
  ≤10.7 GB (FACTS.md:50-62).
- **gain arithmetic:** realisable ≤ D13's cost-min-width ceiling **1.55% < 3% bar**
  (SIXTY_LOG.md:121-126), i.e. 12.19 → ~12.4 tok/s (DERIVED from FACTS.md:12). Even a perfect
  predictor cannot beat Bound 3 (23.6–24.7 tok/s) and the widening byte tax (D15) cancels most
  of the τ gain. Byte target at unchanged τ is ≤174 MB/token (FACTS.md:144); this idea moves
  `b` by <3%, so it cannot approach it.
- **dead-list check:** closest = **D13 abort rows / cost-min width** (KILL, 1.55%<3%,
  SIXTY_LOG.md:121-126; FACTS.md:119,122), **D28 cost model** (dup kill — model already exists,
  SIXTY_SHORTLIST.md:122; w0-F6-a.md:26), **D25 drafter routing head** (KILL ≤2%, adds resident
  weights + forbidden retrain, SIXTY_LOG.md:232-238), **D14 overlap-biased q̃** (KILL ≤2%,
  SIXTY_LOG.md:126-130), and **L12's ≤3-layer information wall** (w1-L12-phys.md:22-35).
  Changed condition claimed: `costs[R]` has no residency term at all today
  (`VerifyBudget.hpp:18-24`) and route+feature data now on disk permits an offline estimate.
  But D13's τ-vs-byte trade is capacity-independent — measured at 15 GB where the arena is more
  generous — so 10.7 GB cannot improve on it. The change buys a cheaper kill, not a new lever.
- **cheapest offline test:** **Oracle-width upper bound.** From `routes.jsonl` (592 cycles × 48
  layers, 8 rows × 11 routes, `inverse` arena slot — FACTS.md:101-103) compute, per cycle, the
  cold-expert bytes and τ contribution of every row subset (1..8). Choose per cycle the subset
  maximising τ/byte with *perfect* cache knowledge, feed the resulting (τ_opt, B_opt) to
  `model/speed_model.py` (FACTS.md:129). Any drafter predictor is strictly worse than this
  oracle. **Kill if oracle Δtok/s < 3%** (expect 1–2% from D13). Separately regress
  "drafter confidence/entropy → cycle miss bytes" on the proofreader set; NOTE the join is
  only aggregate — routes.jsonl is 10.7 GB / 592 cycles (FACTS.md:101) while the drafter set is
  15 GB / 3154 cycles (FACTS.md:104-105), so cycles cannot be paired 1:1.
- **confidence:** low — the τ ceiling is measured not guessed; every mechanism this signal
  could drive (cost-min width, route head, q-bias, union byte budget) is already killed, and
  the new data only lowers the cost of confirming the kill.

## Recommendation to coordinator
Record L16 as **bounded out**: ≤+3% tok/s realistically (≈12.3–12.6), structurally unable to
reach 24.4. The oracle-width offline test above is the cheapest decisive shot — it needs no
engine build and bounds the whole lens rather than one implementation. Effort belongs in lenses
that change `b`/`G`/`h` (L17–L24, L30–L32, L25/L27), which the frame (FACTS.md:144-147) identifies
as the only path to 24.4.
