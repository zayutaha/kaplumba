# T02 wave 03 — tier EVICTION ordering beyond LRU

Team lead T02-w03. 5 subagents s1..s5 launched in parallel; all 5 produced a policy, official
score2t.py runs (controls + quick sweeps + at least one full run each), and a findings file.
Theme: tier_victims ordering — recency/reuse distance, frequency, layer, routing-weight mass,
and predicted next use. Today-exclusive baseline cross_S40_T30 = 68.56 (MEASURED); Belady bound
75.33 (MEASURED); prior team champion `T02-w02-s2-co-time-weighted-fit` = 72.54 full.

## Best score this wave (from leaderboard, MEASURED)

**72.80 primary cross_S40_T30, gain +4.24** — author `T02-w03-s5-forward-mu8-full`, policy
`/Users/zayaantaha/.kaplumba/dev/r96/policies/T02-w03-s5-forward-mu8.py` (sha `5a70643a8e`).
Full official scorer, cross T20 68.45 / T40 **76.32**; +0.26 primary and +0.27 cross-T40 over
the prior champion 72.54 / 76.05 (DERIVED from MEASURED full runs). Gap to Belady narrows from
2.79 to 2.53 pts (DERIVED).

```json
{"time": "12:45:39", "author": "T02-w03-s5-forward-mu8-full", "policy": "/Users/zayaantaha/.kaplumba/dev/r96/policies/T02-w03-s5-forward-mu8.py", "sha": "5a70643a8e", "quick": false, "primary": 72.8, "today": 68.56, "bound": 75.33, "gain": 4.24, "all": {"sc1_S40_T20": 66.45, "sc2_S40_T20": 66.05, "cross_S40_T20": 68.45, "sc1_S40_T30": 70.25, "sc2_S40_T30": 69.86, "cross_S40_T30": 72.8, "sc1_S40_T40": 73.46, "sc2_S40_T40": 73.19, "cross_S40_T40": 76.32}, "secs": 5.6}
```

Board note (MEASURED, later in the same session): other teams have since scored higher
(e.g. T05-w03-s1 75.78 full); this section reports this team's wave best as requested.

## Results table

| id | experiment | best full primary | vs prior champ 72.54 | verdict |
|---|---|---|---|---|
| s1 | true tier LRU: re-stamp `tl` on tier hits | 68.56 | −3.98 | DEAD (exact no-op) |
| s2 | recency-gated decayed frequency (LFU among oldest G) | 70.48 | −2.06 | DEAD (monotone; pure LFU best) |
| s3 | neighbor-layer pooling of the time-weighted co matrix | 72.54 | 0.00 | DEAD/neutral (any β>0 hurts) |
| s4 | routing-weight-weighted active query on champion affinity | 72.54 | 0.00 | DEAD/neutral (any α>0 hurts) |
| s5 | time-weighted forward next-cycle demand channel (MU=8) | **72.80** | **+0.26** | **KEEP** |

All controls reproduced their parent exactly (s1 control 68.56, s3 β=0 72.54, s4 α=0 72.54,
s5 MU=0 72.54; MEASURED), so all deltas are attributable to the single changed tier signal.

## What was learned

1. **Predicting next use beats describing current use.** The only winner adds a forward
   transition matrix `tr[L][sel_i, sel_{i+1}]` (same 0.99 time weighting as the champion co
   matrix) and evicts by mean-normalized `co_score + MU*tr_score`. Gains grow monotonically
   with MU over the measured range 0.1→8 (quick 72.59→72.80) and survive the full run at all
   tier sizes — moving the tier signal from "who is active now" toward the Belady "who is
   needed next" is the productive direction.
2. **Structural LRU repair is impossible under exclusive semantics (s1).** The scorer promotes
   tier hits into the arena *before* `observe`, so a re-stamped expert is no longer in the tier
   when `tier_victims` runs; `tier_keep` overwrites the stamp on re-admission. 39,976 re-stamps
   fired but 0/6,540 victim sets changed (DERIVED from the agent's local diagnostic) — the
   result is byte-identical to Today. Do not retry hit-based LRU re-stamping.
3. **Frequency must not be gated or blended once affinity is present (s2).** Restricting LFU to
   the oldest candidates rises monotonically toward pure LFU (70.48) and never finds an
   interior optimum; earlier rank-blends of frequency with affinity were also regressions.
4. **"More context" signals are consistently neutral-to-harmful (s3, s4).** Pooling co matrices
   across neighbor layers (β=0.10→72.53, 0.50→72.28) confirms the earlier query-side
   neighbor-layer dead end. Weighting the active query by routing-weight magnitude is also
   monotone-decreasing (α=0.10→72.54, 1.0→72.40), consistent with prior findings that raw
   routing magnitude is noise; use its *transition* structure, not its magnitude.

## Dead ends (do not repeat)

- True tier-LRU re-stamping on hits — exact no-op, 68.56 (s1); neutral even as affinity tie-break.
- Recency-gated LFU — monotone to pure LFU 70.48, no interior optimum (s2).
- Neighbor-layer pooling of co matrices — any β>0 loses (s3); joins query-side neighbor-layer
  and global cross-layer recency as dead layer signals.
- Routing-weight weighting of the active set — any α>0 loses (s4); joins routing-weight mass
  and routing-weight admission gates as dead.
- Already dead from earlier waves: decayed active-window query, freq rank-blend, arena-decay
  tuning, pure gating mass, global recency + gap EMA.

## Next ideas

1. Tune MU beyond 8 (16/32/64/128 policies exist but were unscored due to scorer-slot
   contention) and test row-conditional normalization `P(e next | x now)` for the transition
   channel; s5's quick curve had not flattened at MU=8 (GUESS: a few more tenths available).
2. Add the forward-transition channel to the **arena** eviction score as well; the exclusive
   tier takes what the arena drops, so a next-use-aware arena might feed better residents.
3. Combine the time-weighted co channel with a rank-normalized successor channel (T05-w01-s5
   quick 73.51) plus a small LRU component, keeping the cheap mean-normalized blend of s5.
4. Decode-only / phase-conditioned transition fitting (the current `fit` mixes prefill and
   decode cycles); routing *changes* over a session may make recent transitions more reliable.
