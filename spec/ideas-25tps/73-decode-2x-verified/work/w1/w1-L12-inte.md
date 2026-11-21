# L12 — integrator report (w1-L12-inte)

## What today's shipped stack does that BLOCKS this lens (and what I therefore did NOT propose)

L12 = reweight the DFlash proposal q toward tokens whose experts are resident, using the fact that
rejection sampling returns target p for ANY full-support q. The exactness premise is TRUE
(`sampling.metal:1359-1530` writes q_probs, the draw at 1508-1520 uses exactly those q_probs, and
acceptance reads the same q via `sparse_lookup` at 1649-1666). But three shipped facts neuter it:

1. **The byte prize is discounted 31% by the page-cache L2.** f = 0.301 of bytes are already served
   free from Cached Files (FACTS.md:131, :17), so effective marginal cost is 0.142 ms/MB vs 0.2068
   flags-off (FACTS.md:19-24). L12's only output — fewer SSD bytes — is worth ~31% less than when the
   old kills priced it.
2. **The adaptive verifier's acceptance model is calibrated to the UNBIASED q.** Row choice maximises
   E[accepted]/cost with a *learned logistic* acceptance model plus an online a+b·R cost
   (FACTS.md:75-76, `VerifyBudget.hpp:77`). Any residency bias changes E[accepted], so the row chooser
   mis-prices rows until the two are co-calibrated. The only shipped q-injection hook is
   `SPLASH_DRAFT_MATCH_PENALTIES` (`DraftSelector.cpp:34-48`) — a *presence* penalty that was measured
   NEGATIVE online (spec 21, `README.md:23`). Plumbing exists; its last use case is dead.
3. **The residency signal is private and shallow.** Arena slot map lives in `ExpertStore::Impl`
   (44 notes:11); the token-only table covers ≤3 layers → ≤8.8% of draft misses addressable, ≤6.5% of
   bytes (44 notes:9-10, SIXTY_LOG:128-133). There is no host→GPU path for a per-candidate residency
   logit in `draft_select_dflash`. Greedy lanes never consult q, and the metric is sampled, so the
   exactness holds — but the *data* does not exist in the sampler.

**The L12 trade-off, made explicit (the lens's own question).** Bias lowers bytes/cycle by ε and
lowers acceptance (hence τ) by δ. From FACTS.md:131-132: wall_cycle = G + B(1−f)/R, G = 32.73 ms,
B = 971 MB/cycle, f = 0.301, R = 4.84 GB/s → SSD part X = 140.2 ms, base cycle = 172.9 ms
(reproduces FACTS.md:15's 168.2 ms within 3%). Then

    tok/s ratio = (1−δ) · (G+X) / (G + X(1−ε)),   breakeven  δ ≤ 0.811·ε     (DERIVED)

A 2% byte cut tolerates only 1.6% τ loss. This δ<0.811ε gate is the whole L12 story; every idea
below is priced against it.

---

### IDEA 1 — mincore()-aware proposal: steer q to arena ∪ OS-page-cache residency
- lens / stance: L12 / integrator (pair: cache-aware q × the shipped READ_CACHE page-cache L2).
- mechanism: In `draft_select_dflash` (`sampling.metal:1384-1433`), add a small per-candidate logit
  bonus `+β·resident(candidate)` *before* the softmax that writes q_probs, renormalising over all 16
  candidates so support is unchanged. `resident` = OR of (a) the arena `inverse` slot map from
  `routes.jsonl`/`ExpertStore` and (b) `mincore()` on the cacheable expert fd that READ_CACHE already
  uses (FACTS.md:87-88). Reuse the existing penalty-word buffer (`sampling.metal:1366,1409-1420`) as
  the transport; no new GPU buffer. Bias only sampled lanes (greedy path untouched).
- exact because: rejection sampling is exact for any full-support q; the SAME biased q is used in the
  draw (1508-1520) and in acceptance (`sparse_lookup`, 1661-1666), so the stationary distribution is p
  exactly. mincore only *reads* residency — it never faults pages in, so Cached Files does not grow
  (standing rule). Residency is a function of past cycles, not this cycle's draws → no distribution leak.
- memory delta: 0 MB steady. A ≤248,320-bit residency bitmap (~31 KB) + a 512-entry score table, both
  host/scratch. No change to arena, page cache, drafter, or quantisation.
- gain arithmetic: DEAD baseline first: spec 44's arena-only, ≤3-layer signal gives ε≤0.065
  (44 notes:10). With δ=0 that is only 12.19→12.54 tok/s at h=0 (DERIVED; ratio
  172.9/(32.73+140.2·0.935)=1.056). CHANGED CONDITION: the shipped page-cache L2 (f=0.301,
  Cached Files ≈3.7-3.9 GB, FACTS.md:17) is a second cheap set the old kills never saw; arena+page
  cache ≈4.97+3.8 ≈ 8.8 GB of the 51.15 GB experts (FACTS.md:53,70) → ~17% of bytes are "cheap" vs
  ~10% arena-only. Treat ε as a GUESS to be proven offline: if the union signal lifts ε from 0.02 to
  0.065 while δ stays ≤0.05, the gate δ≤0.811ε (=0.053) is just met → +5.6% at h=0; under the C-lens
  stack (h=1, R=6.69, FACTS.md:140) ε=0.065 gives 21.66 tok/s. L12 alone CANNOT reach 24.4 (needs
  ε≈0.17 at h=1+R, FACTS.md:144-145); it is a stackable byte-cut, not a 2x lever.
- dead-list check: closest kill is D14 = spec 44 residency-biased q̃ (KILL, ≤6.5% bytes, ~2% real,
  `w0-F8d-a.md:18`, SIXTY_LOG:128-133) and "cache-aware candidate rescoring" (KILL, oracle ceiling
  +3.5%, `w0-F8a-b.md:8`). Changed condition with numbers: both priced an ARENA-ONLY cheap set of
  ≤4.97 GB with token-only ≤3-layer coverage; the shipped READ_CACHE L2 adds ≈3.8 GB of page-cache
  residency that mincore can target, almost doubling the steerable set. Also distinct from spec 68's
  learned proofreader (NO-GO, `t3-report.md:158-159`): that tried to *replace* candidate 0 with an
  8%-precise alternate; this gently reweights among the existing 16 with norm preserved.
- cheapest offline test: join `draft_reference.bin` (3,154 cycles×7×16 candidates + q + logits;
  FACTS.md:105) with `routes.jsonl` `inverse` slot map (FACTS.md:101-102) and a synthetic page-cache
  residency bitmap; sweep β, replay exact rejection sampling, and feed (τ, MB/token) to
  `model/speed_model.py` (FACTS.md:129). Caveat to check FIRST: the two captures are @15GB vs @10.7GB
  and may not share a cycle index — if they cannot be joined, the test is impossible and the idea dies.
  Sabotage: set β=0 → script must reproduce the ≤1.55% dead width result; set residency=all-zero →
  byte saving must go to 0.
- confidence: low-med — exactness airtight and the changed condition (page-cache L2) is real and
  measured, but the join is unverified and the τ-loss δ is unmeasured (spec 68 shows q-biases can be
  brutally expensive: alternate precision 5.6-8.5%, t3-report.md:120-128).

### IDEA 2 — Co-calibrate the residency bonus with the adaptive verifier's cost model (L12 × L14)
- lens / stance: L12 / integrator (pair: cache-aware q × the row chooser whose acceptance model it breaks).
- mechanism: The same residency signal that biases q must be fed into `VerifyBudget`'s a+b·R cost
  (`VerifyBudget.hpp:18-24`, `sampling.metal:1594-1606`): a resident-heavy extra row is both more
  likely to be accepted (q steered toward it) AND cheaper to read. Today the cost table is a global
  wall-time fit LINEAR in row count, so it cannot see either effect, which is exactly why the
  wider-verify sweep was killed (more rows cost more than τ gains, FACTS.md:29). Store a per-row
  marginal-miss price from the lookahead route buffer (`ExpertLookahead.hpp:3-8`) and make the
  logistic acceptance model condition on the bonus β, so row selection and proposal bias are one
  joint objective instead of two mismatched calibrations.
- exact because: the set of rows verified is a stopping time on draft confidence and *past* cache
  state only, never on this cycle's target draws; any chosen prefix is verified by the exact rule
  (`sampling.metal:1649-1672`). Reweighting q and re-pricing rows both stay distribution-exact.
  This is a calibration change, NOT drafter retraining (banned) — the logistic model is a tiny online
  fit, not the drafter network.
- memory delta: 0 MB steady (reuse the lookahead route buffer and the existing cost table).
- gain arithmetic: MEASURED anchor — all-rows verify @15GB reached τ 2.38 vs shipped 2.055 (+15.8%)
  but cost 237 ms/cycle (FACTS.md:28-29). DERIVED: if co-calibration lets the chooser keep extra rows
  only when their marginal bytes ≈0, B stays ≈971 MB/cycle while τ→2.38. At h=0 this is
  2.38/0.1729 = 13.8 tok/s; the gain only becomes large when it multiplies with the C-lens: at
  h=1,R=6.69 (cycle 101.5 ms) τ=2.38 gives 23.5 tok/s, and a residual ~5% byte cut (IDEA 1's pool)
  reaches ≈24.4. Both factors required (FACTS.md:145). Every number past the cited τ and B is
  DERIVED and assumes δ≈0 — the offline test must prove the assumption or the entire gain collapses
  through the δ≤0.811ε gate.
- dead-list check: closest kills are the verify-width sweep (1.55% < 3% bar, `w0-F8c-a.md:70`) and
  cost-min-width (D13, `SIXTY_LOG.md:121-126`): both varied the NUMBER of rows at uniform per-row cost.
  Changed condition: the bias makes extra rows non-uniform (resident ones nearly free), so the term
  that capped width is removed. Also distinct from spec 68's proofreader (NO-GO): that changed WHICH
  alternate token, not the cost model that decides row count. NOTE this overlaps `w1-L13-inte.md`
  IDEA 1 (same residency-bias→width multiplication); the incremental contribution here is the
  explicit identification of the acceptance-model miscalibration as the blocking coupling, and the
  δ≤0.811ε survival gate the coordinator should apply to that idea.
- cheapest offline test: replay `routes.jsonl`, implement the cost table + logistic acceptance model
  in numpy with and without the per-row price/β coupling, and compare (τ, selected-row union bytes)
  against the shipped selection. Sabotage: set every row price equal and β=0 → must reproduce the
  shipped selection and the ≤1.55% dead width result.
- confidence: low-med — the τ headroom is measured, but co-calibration is unproven and the q-bias
  acceptance loss at 10.7 GB is exactly the unmeasured quantity that killed spec 68 online.

## Integrator bottom line
L12 is multiply-dead as a standalone (~2%, below the +3% bar; D14/spec 44/cache-aware rescoring/spec 68)
and is NOT a path to 24.4 by itself (ε ceiling ≤0.065 → ≤12.54 tok/s at h=0, ≤21.66 at h=1+R).
Its honest role is a **stackable byte-cut whose exchange rate is set by the C-lens overlap**: with G
hidden and R=6.69, a 6.5% byte cut is worth ~+1.4 tok/s, and it only helps if the acceptance loss
clears δ≤0.811·ε. The pair that genuinely MULTIPLIES is L12 × C-lens overlap (h,R) — overlap changes
the value of every byte L12 saves — plus a weaker two-way tie to verify width (L12 makes rows cheap;
width gives L12 more candidates to steer among, capped by the 2.09× union growth, SIXTY_LOG:135-141).
Neither reaches 2x alone; both need the frame levers of FACTS.md:141-147.
