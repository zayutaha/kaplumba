# w1-L10-cont — L10 (multi-candidate verify), stance: contrarian

## Frame attack (why L10 is mostly a dead end as a *primary* lever)

**K1 — the τ asymptote.** The adopted model `wall = G + B(1−f)/R`, `tok/s = 1000τ/wall`
(FACTS.md:130-132; model/speed_model.py:14-16) with G=32.7255 ms, R=4.84 GB/s, f=0.301, o=0
(FACTS.md:131-133) gives, for fixed bytes/token x=472.6 MB (FACTS.md:14):

    lim(τ→∞) tok/s = 1000·R / (x·(1−f)) = 4840 / (472.6·0.699) = 14.65 tok/s   [DERIVED]

L10's *entire* mechanism is raising τ. So at today's bytes/token, multi-candidate verify cannot
exceed ~14.7 tok/s no matter how many candidates it verifies. The FACTS numbers that make it
impossible are **472.6 MB/token (FACTS.md:14)** and **R=4.84 GB/s (FACTS.md:20-21)**. To reach
24.4, bytes/token must first fall to ≤185 (FACTS.md:33) — a different lens (A/E). L10 is a
*multiplier behind* those levers, never the lead.

**K2 — even free rows are short.** Grant the impossible best case that extra verify rows cost
zero SSD bytes, so bytes/cycle stays at B=971 MB (FACTS.md:15). Then wall=173.0 ms and:

| variant | τ | tok/s if rows are FREE (flat B) | tok/s if bytes/token flat |
|---|---|---|---|
| BASE | 2.055 | 11.88 | 11.88 |
| W=8 realistic (70 impl.notes:38-39) | 3.1395 | **18.15** | 12.71 |
| oracle top-8 (68 t2/report; F8c-a:46) | 3.64 | **21.05** | 12.95 |
| D11 proofreader (F8d-a:15) | 5.53 | 31.97 | 13.48 |

All values DERIVED from FACTS constants. τ needed for 24.4 at flat B=971 is **4.22** — above
both the realistic (3.14) and oracle (3.64) multi-candidate ceilings. So plain multi-candidate
verify on the existing ranked candidates cannot reach 24.4 even with free rows. D11 passes on
paper but is a *compute-for-bytes* trade (lens L45), adds an unmeasured 25 ms forward
(F8d-a:15), and is not free.

**K3 — the union eats the τ gain, and exactness already failed once.** Sibling rows multiply
expert-union bytes 2.09× (21.8→45.5 experts, F8d-b:21) for only ~1.10× τ; i.e. ΔB/B≈1.09 ≫
Δτ/τ≈0.10, so bytes/token *rises* and speed falls. Measured tree/sibling: cycles 112→237 ms,
demand 93→259 MB/emitted token (F8c-b:15, 67/02-answer.md:9). "Exact" multi-candidate is not
automatic: sampled auto-width had no distribution guarantee (F8e-c:26, P(A)=0.49959 vs target
0.31581), and production already caps sampled verify at 4 rows with 0% further trace gain
(README.md:35, F8a-a:44).

---

### IDEA 1 — Make the adaptive verifier's *cost* residency-aware (the missed angle)
- lens / stance: L10 / contrarian.
- mechanism: The shipped adaptive sampled verifier picks rows by E[accepted]/cost with cost
  `a + b·R` where R = number of rows (FACTS.md:74-76). R is blind to the dominant cost at
  10.7 GB: whether the row's experts are resident. Before verification, compute each candidate
  row's marginal SSD bytes = (union of its top-k experts minus arena-resident slots) × 2.405 MB
  (FACTS.md:70) from the already-computed router logits + slot table; replace `b·R` with that
  byte term. Add a sibling row only when its marginal union bytes are ~0 (resident) or its
  E[accepted]/byte beats the current row. Pure change to row *selection*, not acceptance.
- exact because: the verified candidate set may be any function of past state (cache, router
  logits); the acceptance rule `u·q < p` with residual resampling and the proposal q are
  unchanged (FACTS.md:77), so greedy tokens and the sampled distribution are identical for any
  chosen row set. Do NOT reweight q (that is L12). W=2 exact level-1 p is already derived
  (70 impl.notes:35-42); higher W needs the SpecInfer correction and sabotage-tested enumeration.
- memory delta: 0 MB (reuse arena slot table and router logits; a few counters). Total stays ≤10.7 GB.
- gain arithmetic: This recovers the τ gain without the byte penalty. Best case (free/extra
  rows resident, flat B=971): τ=3.14 → 18.15 tok/s, oracle τ=3.64 → 21.05 tok/s — both BELOW
  24.4 [DERIVED from FACTS:14-15,20-21,33; 70 impl.notes:38-39]. If rows are not resident,
  D15's 2.09× union gives bytes/token up and speed down (K3) [DERIVED]. So this is a multiplier:
  it can bank part of a future bytes/token cut into extra τ, but cannot reach 24.4 itself.
- dead-list check: closest = cost-min verify width (F8c-a:70: 49.18→48.42 ms/token = 1.55% <
  3% gate) and verify-row truncation (README.md:35, S3 +0%). Changed condition: both optimised
  row count / ms/token with a learned a+bR cost that ignores residency; at 10.7 GB hit is 52%
  (FACTS:14) and row cost varies >2× with residency, which a+bR cannot see. Spec 73 explicitly
  allows multi-candidate verify (F8c-b:83). Note K1/K2 still cap the upside — this is not a
  resurrection of a killed *speed* claim.
- cheapest offline test: on routes.jsonl (FACTS:101), for each cycle compute union SSD bytes of
  the current row set vs each added sibling; on draft-reference.bin (FACTS:105) estimate the
  acceptance gain. Reject a row if ΔB/B ≥ Δτ/τ. Histogram the fraction of candidate rows with
  marginal union bytes ≈0 — that fraction is the realisable ceiling of this idea. No model load.
- confidence: med — exactness clean and the residency-blind cost gap is real, but the τ ceiling
  (K1/K2) bounds standalone value; needs lens A/E first.

### IDEA 2 — τ-gate: reject every L10 variant whose ceiling is <4.22 before spending build time
- lens / stance: L10 / contrarian.
- mechanism: Adopt a single decision rule for all future verify work: a multi-candidate variant
  is fundable only if an offline counterfactual holds bytes/cycle flat (or lower) while raising
  τ to ≥4.22 (the τ required for 24.4 at B=971 from the calibrated model). Compute τ from
  draft-reference.bin target probs under exact rejection sampling; compute bytes/cycle from
  routes.jsonl union misses. This turns "τ went up" claims into the only metric the speed model
  rewards. No engine change.
- exact because: n/a — analysis/gate, not an output-changing mechanism. Any variant that passes
  must still carry its own greedy-identical + distribution-exact proof (A4).
- memory delta: 0 MB.
- gain arithmetic: τ=4.22 needed at flat B=971 [DERIVED: 24.4·173.0/1000]. Existing ranked-candidate
  multi-candidate ceilings are 3.14 realistic / 3.64 oracle [70 impl.notes:38-39; F8c-a:46] →
  18.15/21.05 tok/s; all fail the gate. Only D11's 5.53 [F8d-a:15] passes on paper, with an
  unmeasured 25 ms forward that would raise the τ bar to ~4.83. Budget the gate, not the idea.
- dead-list check: not a re-proposal — it is the gate that should have killed the 67/70 verify
  work earlier. It operationalises the existing KILLs (F8c-a:70, F8c-b:15, README.md:35) rather
  than bypassing them; spec 73's allowance of multi-candidate verify (F8c-b:83) changes the rule,
  not the physics, and the gate enforces that distinction.
- cheapest offline test: a ~30-line script over routes.jsonl + draft-reference.bin emitting
  (τ, bytes/cycle, tok/s via FACTS constants) per candidate configuration; sabotage by forcing
  bytes/cycle to scale with τ must flip the verdict (it does: 21.05 → 12.95 tok/s).
- confidence: high — pure arithmetic on committed FACTS numbers, no unmeasured mechanism.
