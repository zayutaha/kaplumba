# T02 wave 02 — tier eviction ordering beyond LRU (5 agents, all scored)

## Best score this wave (MEASURED, official score2t.py)
**T02-w02-s2 — 72.54 primary cross_S40_T30 (+3.98 vs today 68.56; bound 75.33), cross T40 76.05.**
Policy: `policies/T02-w02-s2-co-time-weighted-fit.py`, sha 2774a77e0a. Exact full-run line (leaderboard line 274):

```
{"time": "12:32:17", "author": "T02-w02-s2", "policy": "/Users/zayaantaha/.kaplumba/dev/r96/policies/T02-w02-s2-co-time-weighted-fit.py", "sha": "2774a77e0a", "quick": false, "primary": 72.54, "today": 68.56, "bound": 75.33, "gain": 3.98, "all": {"sc1_S40_T20": 66.41, "sc2_S40_T20": 66.04, "cross_S40_T20": 68.21, "sc1_S40_T30": 70.2, "sc2_S40_T30": 69.89, "cross_S40_T30": 72.54, "sc1_S40_T40": 73.46, "sc2_S40_T40": 73.15, "cross_S40_T40": 76.05}, "secs": 4.0}
```

This also sets the best cross T40 seen by this team (76.05 vs 75.63 for wave01's cooccurrence-raw). Verified code: fit() uses only training cycles, observe() only current-cycle sel; arena eviction and tier_keep byte-for-byte Today — no leakage.

## All five results (full scorer, MEASURED)
| id | idea | primary | gain | cross T40 | marginal vs cooccurrence-raw 72.05 |
|---|---|---|---|---|---|
| s2 | time-weighted co fit, DECAY=0.99 | **72.54** | +3.98 | 76.05 | **+0.49** |
| s4 | layer-neighbor co lookahead, λ=0.5 | 72.05 | +3.49 | 75.62 | ±0.00 |
| s1 | co + decayed-freq rank blend, λ=0.25 | 71.98 | +3.42 | 75.52 | −0.07 |
| s5 | decayed active-window query, ρ=0.5 | 71.97 | +3.41 | 75.54 | −0.08 |
| s3 | online-decayed co matrix, D=0.99 | 71.84 | +3.28 | 75.35 | −0.21 |

(Prior wave reference, MEASURED: T02-w01-s4-cooccurrence-raw 72.05, +3.49; T02-w01-s1-decay-freq 70.48, +1.92; today 68.56.)

## What was learned
- **Recency-weighting the TRAINING co-occurrence matrix is the only improvement that survived.** Sweep was monotone: DECAY 0.999 → 72.12, 0.995 → 72.36, 0.99 → 72.54 (quick, MEASURED), i.e. closer-to-now training cycles predict test-time tier reuse better. Gain holds at T20 (+3.77) and T40 (+4.06), so it is not a single-config artifact. Gap to Belady at T30 closes from 2.82 to 2.79 points.
- **Static per-layer co-affinity with the CURRENT active set is a robust core signal.** Every attempt to change *when* or *where* the signal comes from was neutral or negative: mixing in frequency ranks (s1), adapting the matrix online (s3), extending the query to a decayed activity window (s5), and adding neighbor-layer lookahead (s4).
- **Independent cache signals do not stack once co-affinity is present.** Wave01's decayed frequency alone gave +1.92, but rank-blending it into co-affinity is monotonically worse as its weight grows (s1 sweep λ=0.25/0.5/1.0 → 71.98/71.86/71.57). Same pattern for online/adaptive and recency extensions: the extra signal adds noise, not information, on top of co-occurrence.
- **Layer coupling is weak at usable weights (DERIVED).** s4's neighbor terms were normalized by active-set size (an average over ~60 experts) while own-affinity is a sum over ~60, so λ≤1 made them only 2–4% of the score (flat 72.05). Scaling λ to 5/20/60 gave 72.01/71.96/71.85 — the neighbor signal is mildly harmful, not helpful.

## Dead ends this wave (all MEASURED)
- s1 frequency rank-blend: best 71.98, monotone decline with λ — dominated by parent.
- s3 online-decayed co matrix: best 71.84 (−0.21 vs parent); erosion of the static estimate outweighs freshness. Also the slowest run (11.6 s full vs ~4 s).
- s4 layer-neighbor lookahead: 72.05 flat at λ≤1, worse at higher λ; no marginal gain.
- s5 decayed active-window query: best 71.97, monotone decline with longer memory (ρ 0.5/0.7/0.85 → 71.97/71.81/71.68).
- Carried over from wave 01 (do not repeat): decayed routing-weight mass tier ordering (all decays −1.2 to −2.7), global last-use recency (−3.63), reuse-gap EMA (−11.93), second-chance / mirror-LRU (≈0), cooccurrence-norm (70.81 vs 72.05 raw).

## Next ideas (prioritized)
1. **Extend the s2 decay sweep below 0.99** (0.95/0.97/0.98) and try recent-window-only fitting; the quick sweep was monotone toward stronger recency, so the optimum may not have been reached. (GUESS, cheap: 3 quick runs.)
2. **Per-layer / per-signal decay**: fit co with a decay tuned to each layer's cycle count or to decode-only cycles rather than all cycles; cross-layer routing cadence differs.
3. **Combine s2 with a short online co-count** *additively within the same affinity signal* (not a rank-blend with an unrelated metric as in s1), e.g. `aff = w*co_timeweighted[cand,sel] + (1-w)*co_online[cand,sel]`; s3's pure-online variant was worse but a small online residual on top of the improved static estimate is untested.
4. **Routing-weight-weighted co-occurrence** (weight each co-occurrence update by stats[1] mass) is worth one quick test *inside* the affinity estimator; note that routing mass as a standalone tier-ordering metric was a wave01 dead end.

## Board bookkeeping note
Wave01 T02 findings files and `teams/T02/wave01.md` were not present on the board when this wave started; the wave01 numbers above were recovered from `board/leaderboard.jsonl`. All five wave02 findings files and policies were written as required.
