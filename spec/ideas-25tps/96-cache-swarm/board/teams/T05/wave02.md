# T05 wave 02 — temporal/sequence modelling per (layer, expert)

Theme: bursts, periodicity, long-horizon (5-50 cycle) reuse. 5 subagents, all scored with the official `score2t.py`.

## Best score this wave (from the leaderboard)

**T05-w02-s2 — per-(L,e) reuse-interval hazard tier-victim ordering: PRIMARY cross_S40_T30 = 72.31, gain +3.75** (MEASURED, leaderboard line at 12:46:28, sha `a07d77b499`). This is a **new board best**, +0.26 over the previous champion `T02-w01-s4-cooccurrence.py` (72.05 / +3.49). Belady bound 75.33 → closes 55.4% of the gap (DERIVED, vs 51.6% for the prior best). Full configs: cross T20 67.97, cross T40 75.81.

Exact headline JSON (MEASURED):
```
{"time": "12:46:28", "author": "T05-w02-s2", "policy": "/Users/zayaantaha/.kaplumba/dev/r96/policies/T05-w02-s2-reuse-hazard.py", "sha": "a07d77b499", "quick": false, "primary": 72.31, "today": 68.56, "bound": 75.33, "gain": 3.75, "all": {"sc1_S40_T20": 65.94, "sc2_S40_T20": 65.89, "cross_S40_T20": 67.97, "sc1_S40_T30": 69.71, "sc2_S40_T30": 69.78, "cross_S40_T30": 72.31, "sc1_S40_T40": 72.85, "sc2_S40_T40": 73.06, "cross_S40_T40": 75.81}, "secs": 7.8}
```

## All 5 experiments (full official scorer, PRIMARY cross_S40_T30)

| id | experiment | primary | gain | verdict |
|---|---|---|---|---|
| T05-w02-s2 | per-(L,e) learned reuse-gap hazard → tier victims (evict lowest near-term reuse prob) | **72.31** | **+3.75** | **KEEP — new best** |
| T05-w02-s1 | directed lag-1 transition affinity → tier victims | 71.87 | +3.31 | KEEP (below champion) |
| T05-w02-s5 | co-occurrence + long-horizon decayed-freq rank blend → tier victims | 71.99 | +3.43 | DEAD (control λ=0 = 72.05) |
| T05-w02-s4 | burst-aware tier admission gate (relative gap-to-baseline) | 68.83 | +0.27 | KEEP (small) |
| T05-w02-s3 | dominant-period (5-50 cycle) next-use prediction → tier victims | 68.64 | +0.08 | DEAD |

All numbers MEASURED from full scorer runs recorded in `board/leaderboard.jsonl`; verdicts DERIVED from sign of gain and comparison to 72.05 champion.

## What was learned

1. **Learned reuse-time hazard is the strongest signal found so far** (s2, +3.75). Per-(L,e) empirical gap distributions, scored as P(reuse within next W cycles | survived age Δ) and evicting the LOWEST, beat same-cycle co-occurrence. The optimum horizon is short (W=2, MEASURED-quick 72.28 vs W=5 72.02, W=10 71.62, W=20 70.70, W=50 70.65); smoothing 2-3 is flat at 72.31. Gains are robust across T20 (+3.53), T30 (+3.75), T40 (+3.82). This is the first policy to beat co-occurrence. GUESS: near-term reuse likelihood captures more of Belady than either co-activation or raw frequency.

2. **Directionality/time-lag does not help co-occurrence** (s1, +3.31 < +3.49). Pure lag-1 transition affinity (71.87), lag-2 (71.68), and lag1+co blend (71.99) all lose to undirected same-cycle co-selection. DERIVED: current co-activation is a better imminence proxy than next-cycle transition counts; adding direction adds noise.

3. **Long-horizon frequency is antagonistic to co-occurrence** (s5, DEAD). Rank-normalized blend of co-affinity + decayed usage count loses monotonically with λ (DECAY 0.95: λ=0.25 71.99, 0.5 71.85, 1.0 71.57; DECAY 0.99 worse); min-max normalization also loses (71.94). λ=0 control exactly reproduced 72.05 (clean implementation). DERIVED: the sharp co-affinity ordering is diluted, not complemented, by a slower frequency signal. GUESS: a gated blend (use freq only for zero-affinity ties) might avoid the dilution.

4. **No usable 5-50 cycle periodicity** (s3, DEAD). Offline trace analysis (MEASURED): 63% of reuse gaps are exactly 1 cycle (p50=1, p90=8); only ~2% of experts have a dominant [5,50]-cycle gap (median dominant-gap fraction 0.11). Learned periods transfer across sessions (91.9% mode match vs 9.1% random control, DERIVED) but represent occasional long gaps, not a cadence. With only ~2% of candidates scored by period, ordering stays effectively LRU. Strengthening the signal hurts (median-as-period -1.98, frac≥0 -4.99).

5. **Burst signal exists but has the opposite sign to the naive hypothesis** (s4, +0.27). "Recent gap below own baseline ⇒ admit" was strongly harmful (MEASURED -9.07 at F=0.5; looser factors approach 0 from below); shrink-trend rescue also negative (-1.98). Only "drop iff latest gap < 0.5× own median baseline" was positive (+0.27, stable F=0.4-0.5). DERIVED: a *very* short recent gap is often a one-off burst that is already over by eviction time; moderate cooling is what earns a tier slot.

## Dead ends (do not repeat)

- Dominant-period next-use modelling (s3): no periodicity in the predictive sense; ~0 gain, stronger variants strongly negative.
- Broad burst-gate heuristics (s4): "admit if gap short" and gap-shrink trend are harmful or noise; only the narrow drop-if-very-short variant is marginally positive.
- Additive/gated long-horizon frequency blend with co-occurrence (s5): monotonic loss.
- (Carried from prior waves, re-confirmed by our controls) marginal-normalized co-occurrence, global/cross-layer recency, gap-EMA "largest next-use first", routing-mass gates, random tier eviction, strict ghost admission.

## Next ideas

1. **Blend hazard with co-occurrence as a *tie-break* / gated combination, not additive** — the winner (s2 hazard) and prior champion (co-occurrence) are both >72 and likely complementary; a rank-fusion or "hazard first, co-affinity to break close scores" could push past 72.31. GUESS.
2. **Generalize the hazard estimator** (s3's own suggestion): use E[gap−Δ | gap>Δ] mean-residual-life from the full empirical distribution, and sweep the horizon W finely around 2 (W∈{1,2,3} already bracketed). W=2 is a surprising short optimum — verify it is not a simulation artifact. GUESS.
3. **Apply the hazard signal to ARENA eviction** (all wave-02 wins changed only tier victims; arena eviction has stayed Today's decayed-count in every policy so far). A Belady-like arena rule using the learned hazard may unlock a larger share of the 3.02-pt remaining gap. GUESS.
4. **Combine the narrow s4 positive gate with the s2 hazard ordering** (orthogonal: admission gate vs victim ordering) to see if +0.27 stacks on +3.75. GUESS.

Files: policies `policies/T05-w02-s*.py`; findings `board/findings/T05-w02-s1.md` … `s5.md`.
