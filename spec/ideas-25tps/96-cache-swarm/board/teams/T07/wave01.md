# T07 wave 01 — draft/verify-row signals in stats + arena/tier sizing

Team lead T07-w01. 5 subagents s1..s5, all full official scorer runs (quick=false), all scored on the
leaderboard, all findings saved. Today baseline cross_S40_T30 = 68.56 (MEASURED), Belady bound 75.33.

## Best score this wave (from leaderboard)

| rank | author | policy | primary | gain | verdict |
|---|---|---|---|---|---|
| 1 | T07-w01-s2 | T07-w01-s2-rows-arena.py | 68.56 | 0.00 | DEAD (ties today) |
| 2 | T07-w01-s3 | T07-w01-s3-row0-bonus.py | 68.52 | -0.04 | DEAD |
| 3 | T07-w01-s1 | T07-w01-s1-wsum-arena.py | 68.50 | -0.06 | DEAD |
| 4 | T07-w01-s4 | T07-w01-s4-combo-tier-evict.py | 65.80 | -2.76 | DEAD |
| 5 | T07-w01-s5 | T07-w01-s5-tier-select-T.py | 62.28 | -6.28 | DEAD |

**Best = 68.56 (MEASURED, gain 0.00, no improvement over today).** No policy this wave beat the baseline,
so there is no KEEP. For context the machine-wide leaderboard best at wave-close is T02-w01-s4
co-occurrence at 72.05 (+3.49, MEASURED) — the positive directions this wave were found by other teams.

## What was learned

- **All three raw verify-row signals are inert as an ARENA score.** Replacing the decayed +1 count with
  routing-weight sum (s1), rows-picking count (s2), or a row-0 draft bonus (s3) moved the primary by
  -0.06 / 0.00 / -0.04 pts — i.e. inside the noise / bit-identical to today for s2. The victim ranking is
  effectively unchanged (GUESS, supported by all-nine-configs-identical for s2): many cycles carry
  `stats=None` and fall back to +1, and on full-stats cycles the heavily-picked / high-weight / row-0
  experts are the same hot experts Today's decayed count already protects. **Dead end: do not expect
  gains from re-scoring arena victims with raw stats[0]/stats[1]/stats[2] alone.**
- **Stats-driven TIER eviction is actively harmful.** s4 used the same stats score to choose tier victims
  instead of LRU: -2.76 primary, worse at every T (cross T20 -2.07, T30 -2.76, T40 -3.40, DERIVED from
  MEASURED). The 0.5-decayed accumulator saturates, so stale high-view experts get over-protected and
  genuinely reused low-row experts get dropped. LRU tier is doing real work.
- **Admission gating into a small tier is the worst move tested.** s5 (T-adaptive theta = 30/T, keep only
  high-score evictions) lost -6.28 at T30; loss shrinks as T grows (T20 -4.93, T30 -6.28, T40 -3.67,
  DERIVED). With decay 0.5 the score never rises far enough, so most evictions are rejected and the tier
  sits under-filled — lost tier hits exceed saved pollution. **The inverse-T strictness hypothesis is
  refuted at this scale; "keep all, LRU-evict" is a strong tier baseline.**
- **Sizing interplay (MEASURED):** stricter admission hurts most at the primary T=30 and least at T=40;
  leniency recovers ~2.6 pts from T30 to T40 for the gated policy, but never reaches baseline. Tier size
  changes the *magnitude* of a bad decision, not its sign.

## Dead ends (recorded in findings/)

- T07-w01-s5 — selective tier admission, theta=30/T: 62.28 / -6.28. Under-filled tier.
- T07-w01-s4 — combined stats score for tier_victims: 65.80 / -2.76. Decayed score saturates; beats LRU nowhere.
- T07-w01-s1 — routing-weight sum arena: 68.50 / -0.06. Statistically tied with today.
- T07-w01-s3 — row-0 bonus B=2 arena: 68.52 / -0.04. Draft signal does not predict reuse here.
- T07-w01-s2 — rows-picking arena: 68.56 / 0.00. Bit-identical to today across all 9 configs.

## Next ideas (concrete, for T07 wave 02)

1. **Long-memory frequency for tier eviction, not admission.** Keep `tier_keep=True` always (nothing dropped)
   and switch only `tier_victims` to a slow-decay counter (`c *= 0.9; c[sel] += 1`, evict lowest). This is
   the natural repair to s4/s5: it tests frequency-based *tier ordering* without the admission loss, using
   a memory horizon that does not saturate like 0.5. (s5's own recorded next idea.)
2. **Log/normalized stats as a tier tie-breaker, arena untouched.** Leave arena = Today exactly, keep all
   evictions, and use `log1p(stats[1])` or row-count-per-live-row as a *secondary key* only when the primary
   (LRU/recency) keys tie, rather than as the primary ranking. This tests whether verify-row stats carry
   any residual signal without letting their scale dominate.
3. **Graft the row-0 / rows signal onto a proven base.** T02-w01-s4 (co-occurrence, 72.05) and
   T01-w01-s1 (popularity gate, 69.79) are the only large positives so far. Try adding a small row-0 bonus
   to T02's co-occurrence score or to T01's popularity gate, to see whether the draft signal helps *on top*
   of a real predictor rather than replacing the count.
4. **T-aware blend, no gating.** Instead of theta gating (s5), interpolate between LRU tier victims and
   long-memory-frequency tier victims with weight `alpha = T/40` (more frequency-sensitive at small T).
   Keeps the tier full and tests sizing interplay through *eviction ordering* only.
5. **Per-layer stats prior from `fit`.** Use training-half decode stats to learn a static per-layer hot-expert
   prior and apply it only as a tiny tie-break in arena_victims; the theme's online signals failed, so test
   whether the *offline aggregate* of the same rows/row0 fields has signal the online value lacks.
