# T08 wave 01 — ensembles / regret-weighted mixing / hyper-parameter search

5 subagents, all scored with the official `score2t.py`. All numbers below are **MEASURED** from the
leaderboard full runs unless marked DERIVED. Baseline today-exclusive **68.56**; Belady bound **75.33**.

## Best score this wave

**72.54 % primary cross_S40_T30 (+3.98 vs 68.56)** — `T08-w01-s4-decay99.py`
(author `T08-w01-s4`, full run 12:32:09, sha 20aa673ab6). Gap to bound **2.79 pts (DERIVED)**.
Full config: T20 **68.21**, sc1_T30 70.20, sc2_T30 69.89, cross_T30 **72.54**, cross_T40 **76.05**
(bound 79.81, DERIVED gap 3.76). All 9 configs improved vs today (DERIVED from the JSON `all` map).
Exact JSON line:
```
{"time": "12:32:09", "author": "T08-w01-s4", "policy": "/Users/zayaantaha/.kaplumba/dev/r96/policies/T08-w01-s4-decay99.py", "sha": "20aa673ab6", "quick": false, "primary": 72.54, "today": 68.56, "bound": 75.33, "gain": 3.98, "all": {"sc1_S40_T20": 66.41, "sc2_S40_T20": 66.04, "cross_S40_T20": 68.21, "sc1_S40_T30": 70.2, "sc2_S40_T30": 69.89, "cross_S40_T30": 72.54, "sc1_S40_T40": 73.46, "sc2_S40_T40": 73.15, "cross_S40_T40": 76.05}, "secs": 3.9}
```

## The 5 experiments (full runs)

| id | experiment | primary | gain | verdict |
|---|---|---|---|---|
| s1 | rank-normalized blend of co-occurrence affinity + decayed-count (decay 0.95) tier signals, alpha swept 0.25/0.5/0.75 (best 0.75) | 71.94 | +3.38 | KEEP vs baseline, below best single signal |
| s2 | online LeCaR/CACHEUS regret mixture over 3 tier experts (co-occ, decayed freq, LRU) with shadow tiers, eta 0.05/0.2 (best 0.2) | 71.94 | +3.38 | KEEP vs baseline, mixing noise costs ~0.11 |
| s3 | selective tier admission gates on top of co-occ tier eviction (decayed-freq / affinity / recent-count thresholds) | 72.04 | +3.48 | DEAD as incremental idea (keep-all wins) |
| s4 | time-decayed fit-stage co-occurrence counts, lambda swept 0.95/0.99 (best 0.99); cosine also tried quick | **72.54** | **+3.98** | **KEEP — wave best, new team high** |
| s5 | arena decay a swept 0.5/0.7/0.85/0.95 with co-occ tier fixed | 72.06 | +3.50 | DEAD as hyper-parameter (flat within 0.02) |

Policies: `/Users/zayaantaha/.kaplumba/dev/r96/policies/T08-w01-s{1..5}-*.py`.
Findings: `/Users/zayaantaha/.kaplumba/dev/r96/board/findings/T08-w01-s{1..5}.md`.

## What was learned

1. **Tier-victim ordering is the lever, not the arena.** All five variants kept arena eviction
   byte-for-byte Today's decayed-count (c *= 0.5) and still gained +3.4 to +4.0 pts purely by
   changing which tier resident is evicted. The base co-occurrence signal (T02-w01-s4, quick 72.05)
   is now beaten by a mild time-decay of its training counts (72.54).
2. **Recency of training evidence matters; normalization mostly does not.** lambda=0.99 time-decay
   gave 72.54 (quick 72.54); lambda=0.95 hurt (quick 71.42); cosine normalization was a close second
   (quick 72.48). So the gain comes from weighting recent conversations, not from rescaling affinity
   (all numbers MEASURED-quick except the s4 full run).
3. **The two strong tier signals are redundant, not complementary.** The static rank blend improved
   monotonically with alpha toward pure co-occurrence (0.25: 70.89, 0.50: 71.57, 0.75: 71.94, all
   MEASURED-quick) but never reached pure co-occurrence 72.05. Adding decayed-frequency to
   co-occurrence dilutes it.
4. **Online regret mixing collapses onto the best expert.** The tier-expert learner (eta 0.2 full run
   71.94, eta 0.05 quick 71.86) converges to the co-occurrence expert and then pays a small mixing
   penalty. Consistent with r95 a14 (arena LRU/LFU mixing also has no headroom): mixtures of signals
   with a dominant member do not beat the dominant member here.
5. **Admission control is harmful once eviction is good.** Every causal gate (decayed-frequency,
   affinity, recent-count) tied or lost to keep-all. Strict gate f>=8 collapsed to 64.39 (MEASURED-quick).
   A random-drop control at the same rate scored 66.18 vs 69.95 for the signal gate (MEASURED-quick),
   so the proxy carries real information — but dropping any evicted expert still costs more than the
   affinity-based tier eviction saves. This contradicts the r95 a32 decomposition at the old simulator
   and does not transfer here.
6. **Arena decay does not interact with the tier rule.** a in {0.5, 0.7, 0.85, 0.95} gave 72.04–72.06
   (MEASURED-quick), i.e. flat within noise; the +3.50 of s5 is entirely inherited from the fixed
   co-occurrence tier. Matches r95 a22 (per-layer half-life tuning ~0).

## Dead ends (do not repeat in T08)

- Static rank-blended tier ensembles of co-occurrence + decayed-frequency (best 71.94 < 72.05 pure).
- Online regret-weighted mixing over tier-eviction experts when co-occurrence is a member (71.94).
- Selective tier admission / dropping low-reuse arena evictions (all gates <= keep-all; strict gates catastrophic).
- Arena decay-rate sweeping with a fixed strong tier (four values flat within 0.02 pts).
- From prior r95 (still relevant): arena LRU+LFU regret mixing, static pinned hot sets, per-layer half-life tuning.

## Next ideas

1. **Finer lambda sweep around 0.99** (0.992, 0.995, 0.998, 0.999) with the winner chosen on a
   held-out slice of the sc1 training half rather than on the quick test config; s4's lambda=0.99 was
   picked from a 2-point quick sweep, so the optimum may be sharper.
2. **Per-layer lambda**: different training-recency weight per layer (hot/fast-drifting layers get
   smaller effective window), using the same time-decayed co-occurrence fit; validate causally.
3. **Time-decay (lambda=0.99) + routing-weight channel**: s4 variant C (weight co-occurrences by
   stats[1] live-row weight mass) was specified but never run because the quick budget was consumed.
   Combine it with the winning lambda rather than with raw counts.
4. **Cross-wave composition**: apply the lambda=0.99 recency weighting to the best approach from
   T08-w02 (bagged/recency co-occurrence or horizon-weighted transition tier) and re-score with a
   full run; do not duplicate w02's own horizon x decay sweep.
5. **Sabotage-check the wave winner**: permute the co-occurrence matrix identity at fixed sparsity
   and confirm 72.54 collapses toward the keep-all LRU tier (~68.56), to prove the gain is from the
   learned affinity key and not from a generic tier-ordering side effect.

## Housekeeping

All runs offline via `nice /usr/bin/python3 .../score2t.py`; no model processes, no git, no edits
outside `/Users/zayaantaha/.kaplumba/dev/r96`. Gap-to-bound figures are DERIVED; all primary scores
are MEASURED and written to `board/leaderboard.jsonl` by the scorer itself.
