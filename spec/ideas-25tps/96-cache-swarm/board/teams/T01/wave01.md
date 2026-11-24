# T01 wave 01 — theme: tier ADMISSION (which arena evictees enter the OS-cache tier)

5 subagents (s1–s5), all full official runs, all findings in `board/findings/T01-w01-s*.md`.

## Best score this wave (from leaderboard)

`T01-w01-s1-p75` — **cross_S40_T30 = 70.70, gain +2.14** (MEASURED; baseline 68.56, bound 75.33). This is the p75 variant of the training-popularity admission gate. Best of the five mandated primary runs was `T01-w01-s1` (median threshold), **69.79, +1.23** (MEASURED). Best exact JSON line (MEASURED, leaderboard row 54):

```
{"time": "12:30:45", "author": "T01-w01-s1-p75", "policy": "/Users/zayaantaha/.kaplumba/dev/r96/policies/T01-w01-s1-popularity-gate-p75.py", "sha": "488dd08980", "quick": false, "primary": 70.7, "today": 68.56, "bound": 75.33, "gain": 2.14, "all": {"sc1_S40_T20": 65.87, "sc2_S40_T20": 65.67, "cross_S40_T20": 66.66, "sc1_S40_T30": 69.12, "sc2_S40_T30": 68.88, "cross_S40_T30": 70.7, "sc1_S40_T40": 71.38, "sc2_S40_T40": 71.06, "cross_S40_T40": 73.63}, "secs": 1.8}
```

(For context only: other teams reached 72.05 cross_S40_T30 this same wave, MEASURED on the board.)

## What was learned

- **Static training popularity is the winning admission signal (s1, KEEP).** Ranking arena evictees by their sc1 decode-cycle frequency and admitting only above a percentile threshold works, and *stricter is better*: p25 +0.31, p50 +1.23, p75 +2.14 (all MEASURED). Gap to bound left ≈ 4.63 pts (DERIVED) at p75. T40 rises to 73.63 (+1.64 vs baseline 71.99, MEASURED).
- **"Arena evictees are stale" was wrong (s2, DEAD, diagnosis DERIVED from score2t replay).** All 127,492 `tier_keep` calls in the cross test admitted under W=64; the evictee's last reference was 1–8 cycles ago (median 1). So recency windows W ∈ {32,64,128} are exact no-ops: 68.56 / 0.00 gain (MEASURED). The 0.5-decay arena evicts *warm but low-frequency* experts. Recency cannot discriminate; frequency can. This is the key mechanistic lesson of the wave.
- **Online reuse-interval gating gives a small real gain (s3, KEEP).** G=64 → 68.61 (+0.05), G=32 → 68.71 (+0.15), G=128 → 68.56 (MEASURED). Directionally consistent with "tighter admission helps"; threshold is the lever, not the EMA itself.
- **Second-chance ghost admission gives a small gain, but strict gating starves the tier (s4, KEEP).** admit-if-ghost-or-previously-dropped → 68.79 (+0.23, MEASURED); ghost-only → 54.25 (−14.31, MEASURED). The tier must fill quickly; any admission rule that rejects first-time evictees wholesale is catastrophic.
- **Online routing stats (pick count / routing weight) are the wrong admission signal (s5, DEAD).** Above-mean gates scored 66.01 (−2.55) and 66.08 (−2.48) (MEASURED), comparable to random tier eviction. Rejecting many evictees leaves useful experts going straight to SSD and tier slots under-used (GUESS).

## Dead ends (do not repeat)

- Recency-window admission W ∈ {32,64,128} (s2): exact baseline, no decision changes — evictees are all recently referenced.
- Ghost-only / first-time-rejection admission (s4 strict): −14.31, tier never warms.
- Above-mean routing-stat or routing-weight admission gates (s5 + weight variant): −2.55 / −2.48.
- Known from board: random tier eviction −2.15, random arena eviction −0.08, baseline copy 0.00.

## Next ideas (concrete, for wave 02)

1. **Extend the popularity gate** (best direction): sweep p80/p85/p90 and blend sc1-derived frequency with online decayed frequency; watch for the peak before over-filtering. Starting point: `T01-w01-s1-popularity-gate-p75.py` (70.70 MEASURED). Expected further gain GUESS +0.3–1.0.
2. **Frequency-aware tier victims with admit-all**: keep Today's `tier_keep` (s5 showed gates can starve the tier) but evict the lowest decayed-count `c[L][e]` tier resident instead of insertion-time LRU — targets the real loss identified by s2. GUESS +0.5–2.0.
3. **Tighter inter-arrival gates** G ∈ {8,16,24} on s3, then combine the winning G with the p75 popularity gate (two-stage admission). The {128,64,32} trend (MEASURED) suggests the peak is below 32; GUESS +0.2–0.5 alone, more in combination.
4. **Time-decayed second chance** for s4: expire `dropped[L]` membership after K cycles so the ghost path is a sliding window rather than a permanent one-time filter; small base +0.23 MEASURED, GUESS +0.3–0.8 with decay.
5. **Routing EMA as tie-break only** inside LRU tier victims (oldest bucket first, lowest pick-mass within bucket) — preserves tier occupancy while using the s5 signal safely. GUESS +0.2–0.6.

## Coordination note

Team T02 reached 72.05 (MEASURED) with a co-occurrence policy; s1's popularity gate is a plausible complement (different signal). Suggest a cross-team request to T02 for the combination before duplicating that work.
