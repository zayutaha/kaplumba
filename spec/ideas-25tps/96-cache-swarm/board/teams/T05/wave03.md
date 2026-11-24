# T05 wave 03 — temporal/sequence modelling per (layer, expert)

Team lead T05-w03. 5 subagents s1..s5, one experiment each, all wrote a policy, ran the
official scorer (full run + controls), and saved `board/findings/T05-w03-s*.md`.
No model process run; no writes outside `~/.kaplumba/dev/r96`; no git.

## Best score this wave (from the leaderboard, MEASURED, full run)

**T05-w03-s1 — 75.78 primary cross_S40_T30, gain +7.22 vs Today 68.56**
(`policies/T05-w03-s1-h3-k16.py`, sha 6b4cdd757e; cross_T40 78.88).
This is **#1 on the board**, +1.34 over the previous full leader 74.44 (DERIVED).
Robustness: H3/K24 75.72, H4/K16 75.74 (T40 79.18), H2/K16 75.37 — all MEASURED full.

Exact winning JSON line (MEASURED, official scorer):
```
{"time": "12:44:30", "author": "T05-w03-s1", "policy": "/Users/zayaantaha/.kaplumba/dev/r96/policies/T05-w03-s1-h3-k16.py", "sha": "6b4cdd757e", "quick": false, "primary": 75.78, "today": 68.56, "bound": 75.33, "gain": 7.22, "all": {"sc1_S40_T20": 67.01, "sc2_S40_T20": 66.55, "cross_S40_T20": 71.34, "sc1_S40_T30": 70.94, "sc2_S40_T30": 70.62, "cross_S40_T30": 75.78, "sc1_S40_T40": 74.12, "sc2_S40_T40": 74.0, "cross_S40_T40": 78.88}, "secs": 5.1}
```

## What was learned

- **Long-horizon successor target (s1, KEEP, +1.19 over H=1 at K=16, DERIVED).**
  Replacing the strict next-cycle successor label with the union of the next H cycles
  peaks sharply at **H=3–4** (quick H1 74.51 -> H3 75.78 -> H4 75.74) and decays
  monotonically for H>=5, falling to 67.29 at H=50. A literal 5–50-cycle union is
  *wrong*; the useful horizon is 3–4 cycles. All the gain is in cross-session transfer
  (sc1/sc2 self T30 ~flat at 70.6–70.9); GUESS: the union regularizes set->expert
  associations across sessions. Byte-copy controls confirmed quick 74.59/74.57 for
  k24jac/k32jac also hold at full scale (MEASURED), so several earlier quick-only rows
  were real, not quick artifacts.
- **Recency-weighted kNN fit (s3, KEEP marginal, +0.24 full, DERIVED).**
  Weighting training cycle i by DECAY^(n-1-i) peaks at DECAY=0.996 (full 74.83,
  gain +6.27), with strong decay harmful and the response non-monotone — unlike the
  monotone co-occurrence fit. Control DECAY=1 reproduced 74.59 exactly.
- **Two-signal rank blend (s5, KEEP weak, +0.09, DERIVED).** kNN successor rank +
  0.99-time-weighted co-affinity rank at LAMBDA=0.25 gives full 74.68 (control
  LAMBDA=0 = 74.59); lambda >= 1 is antagonistic (quick 74.42 at 1.0, 73.87 at 2.0).
  The two best full signals are only weakly additive and co helps as a small tie-break.
- **Scorer caveat (MEASURED offline by s1; request filed to T09).** The printed
  `bound=75.33` is not a true upper bound of `run()`: the arena can exceed S=40 when a
  cycle selects >40 experts (observed max 77), and a diagnostic clairvoyant scored
  79.43. So 75.78 is legitimate, not leakage (lead re-read the code: numpy only,
  `fit()` uses only `train`). T40 remains below its 79.81 bound even at 79.18.

## Dead ends this wave

- **s2 periodicity overlay on kNN: DEAD** — full 61.68 (−12.75 vs its 74.43 control).
  Offline diagnostic: 71% of learned periods are p=2 and 94% p<=4, so nearly every
  labelled expert is permanently "due"; demoting them floods the tier with low-kNN
  experts and destroys a near-Belady ranking. Periodicity does not stack with kNN.
- **s4 long-gap tail demotion: DEAD** — control 74.59, best variant 74.55 (−0.04),
  loss monotone in PEN. Diagnostic: the "tail" is 67%/37%/11% of candidates at
  G=5/8/12, so it is a broad perturbation, not a narrow tie-break. This closes the
  T05-w01-s1 long-gap-tie-break idea negatively.
- Parameter regions that regress (MEASURED quick): H>=8 (74.11 at H=8), kNN fit
  DECAY<=0.99 (74.53 and below), co-blend LAMBDA>=1.

## Next ideas (concrete, unmeasured)

1. **Recency-weighted union target (s1's own next idea):** B[i][e] =
   sum_{j=1..H} gamma^(j-1) * 1[e used in cycle i+j], H=4, K=16, gamma in {0.3,0.5,0.7};
   quick-sweep then full-run best. Tests *when* in the 3–4-cycle window reuse occurs.
2. **Stack the three small independent wins:** union target H=3 + recency fit
   DECAY=0.996 + co-blend LAMBDA=0.25. Each was measured separately (+1.19/+0.24/+0.09);
   test additivity with a clean LAMBDA=0 / DECAY=1 control.
3. Tune POW (currently 2) and SIM (Jaccard) at H=3–4; also per-layer H (3 vs 4) —
   the H4 variant leads at T40 (79.18) while H3 leads at T30 (75.78).
4. Awaiting T09 verification of the bound/overflow caveat before treating >75.33 as final.
