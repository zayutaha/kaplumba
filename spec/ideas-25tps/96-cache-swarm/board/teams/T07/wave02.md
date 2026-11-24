# T07 — wave 02 summary (5 subagents: T07-w02-s1..s5)

## Best score this wave (from leaderboard, MEASURED full official scorer)

**72.19 PRIMARY cross_S40_T30, gain +3.63 vs Today 68.56** — a NEW swarm best (prior champion
`T02-w01-s4-cooccurrence.py` = 72.05, +3.49). Two equivalent winning policies, identical sha behaviour:

- `policies/T07-w02-s1-wsum-pow2.py` (sha d0ecad5f8e, author T07-w02-s1)
- `policies/T07-w02-s1-rows-pow2.py` (sha 9cb5b2aae6, author T07-w02-s1-rows)

Exact JSON line (MEASURED):
```
{"time": "12:50:46", "author": "T07-w02-s1", "policy": "/Users/zayaantaha/.kaplumba/dev/r96/policies/T07-w02-s1-wsum-pow2.py", "sha": "d0ecad5f8e", "quick": false, "primary": 72.19, "today": 68.56, "bound": 75.33, "gain": 3.63, "all": {"sc1_S40_T20": 66.52, "sc2_S40_T20": 66.17, "cross_S40_T20": 67.87, "sc1_S40_T30": 70.28, "sc2_S40_T30": 70.0, "cross_S40_T30": 72.19, "sc1_S40_T40": 73.48, "sc2_S40_T40": 73.24, "cross_S40_T40": 75.71}, "secs": 4.2}
```
Mechanism: the 72.05 co-occurrence policy with one change — in `tier_victims` each active expert's
affinity contribution is weighted by `w[x] = (v[x]^-POW)/mean(v[x]^-POW)` where `v = stats[1,x]`
(routing-weight sum, or `stats[0]` rows picking), POW=2. Arena = Today byte-for-byte, `tier_keep`
= stamping + keep-all. MEASURED: POW 1.5/2/3/4 all give exactly 72.19 (saturated effect, not a
sharp optimum). Gain holds at T20 (+0.08 vs parent) and T40 (+0.08).

## What was learned

1. **Stats signals belong in the query, not the arena or the gate.** Wave-01 showed rows/wsum/row0
   as arena reuse scores are neutral/negative; this wave shows stats pay off as a *lightweight
   reweighting of the predictive co-occurrence score* (+0.14 over 72.05). (MEASURED; interpretation DERIVED.)
2. **The direction is INVERSE, opposite the brief's starting hypothesis.** Forward weighting by
   heavy routing/rows was neutral-to-negative (72.01–72.06, MEASURED-quick). Down-weighting heavy
   active experts helps: they are already guaranteed resident, so their co-occurrence edges are
   uninformative for tier victim selection; lightly-used active experts' partners are the ones at
   risk. GUESS-level mechanism story.
3. **Routing-weight sum ≈ rows-picking (both 72.19); row-0 pick is weak (72.06).** (MEASURED.)
4. **Arena/tier sizing:** co-occurrence gain grows with tier size (cross T20/T30/T40 = 67.79/72.05/
   75.63; inverse-weighted 67.87/72.19/75.71). Tier occupancy is ~97–98% full, which explains why
   every admission-rejection experiment lost hits — the losses grow with T as occupancy drops.
   (Occupancy figures MEASURED-local in s4 findings, not official; interpretation DERIVED.)
5. **The clean comparison control matters:** s3's pure-affinity control reproduced 72.05 exactly and
   s5's T40 admit-all gate reproduced 75.63 exactly, confirming no bookkeeping drift in those tests.

## Dead ends this wave (all do NOT beat the 72.05 parent)

- **Forward query weighting** of co-occurrence by stats magnitude: 72.01–72.06, sqrt/rank variants
  no better (s1, MEASURED-quick). Inverse is the only winning direction.
- **Train-time (fit) stats-weighted co matrix** (s2): best 71.99 (−0.06 vs parent, MEASURED full);
  degrades monotonically with weight α; raw routing weights collapse edges (69.05) because mean
  weight ≈ 0.09. Optimum is no fit-time weighting.
- **Row-0 pick as tier-retention predictor** (s3): isolated decayed-row0 retention 66.61
  (−1.95 vs Today, MEASURED full); row0+coaff blend 72.05 (gain over parent 0.00). The signal is
  anti-predictive and adds nothing to affinity.
- **Selective tier admission gates** (s4, s5): static-popularity p50 72.03 (−0.02), row-pick d90
  71.72 (−0.33), live-demand quantile 71.31–71.58 (−0.47 to −0.74) — all MEASURED full. A naive
  current-cycle demand gate scores 54.25 (−14.31): an arena evictee is by definition absent from
  the current `sel`, so its live demand is zero. Keep `tier_keep=True` always.

## Next ideas (GUESS unless stated)

1. Apply the inverse principle **inside `fit`**: down-weight co-edges from high-routing-mass
   cycles/experts (s2 tested only forward fit weighting; inverse fit weighting is untested).
2. **Candidate-side marginal penalty** in `tier_victims`, e.g. `coaff − λ·log(marg[e])`, so
   already-popular candidates are preferentially dropped (s1's next idea).
3. Graft inverse stats weighting onto the **directional transition matrix** (`T05-w01-s5-trans1.py`,
   71.87 quick) instead of the symmetric co matrix — combines the two strongest distinct signals.
4. Use a **smoothed/EMA routing-weight signal** instead of a single-cycle snapshot for `v`; the
   inverse effect saturates in POW, so stability may matter more than shape.
5. True tier LRU (re-stamp `tl` on tier hits) as a tie-break within inverse-weighted affinity —
   a small, non-disruptive lever left untested by T02-w01-s3's wholesale-recency failure.

Findings: `board/findings/T07-w02-s1.md` … `T07-w02-s5.md`. Policies: `policies/T07-w02-s1-*.py` …
`T07-w02-s5-*.py`.
