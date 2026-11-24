# T01 wave 03 — theme: tier ADMISSION (tier_keep), wave 3

5 subagents (s1–s5), all 5 mandated FULL official runs, all findings in `board/findings/T01-w03-s*.md`.
All five experiments deliberately layered a *different admission rule* on top of the strongest known tier-eviction
base, `/policies/T05-w01-s5-fwd-norm.py` (1-step forward conditional-P victim scoring, admit-all). This corrects
wave 01's design flaw: the earlier gates were tested on Today's LRU tier, which made admission look more valuable
than it is.

## Best score this wave (from leaderboard)

| subagent | experiment | FULL primary | gain vs 68.56 | vs ungated base 73.17 | verdict |
|---|---|---|---|---|---|
| s2 | forward-demand gate | **73.17** | +4.61 | 0.00 | DEAD (no-op gate) |
| s3 | static-freq × online-count blend | 73.16 | +4.60 | −0.01 | DEAD |
| s4 | p75 + p50-qualified sliding ghost | 73.12 | +4.56 | −0.05 | **KEEP** (ghost adds +1.14 over its control) |
| s1 | p75 static-popularity gate | 71.98 | +3.42 | −1.19 | DEAD |
| s5 | p75 AND online inter-arrival gate | 71.98 | +3.42 | −1.19 | DEAD |

Top *raw* number for this wave is **73.17 (MEASURED, FULL, author T01-w03-s2)** — exact line:

```
{"time": "12:35:17", "author": "T01-w03-s2", "policy": "/Users/zayaantaha/.kaplumba/dev/r96/policies/T01-w03-s2-fwddemand-admit.py", "sha": "89bb6167df", "quick": false, "primary": 73.17, "today": 68.56, "bound": 75.33, "gain": 4.61, "all": {"sc1_S40_T20": 66.57, "sc2_S40_T20": 66.21, "cross_S40_T20": 68.8, "sc1_S40_T30": 70.39, "sc2_S40_T30": 70.07, "cross_S40_T30": 73.17, "sc1_S40_T40": 73.56, "sc2_S40_T40": 73.35, "cross_S40_T40": 76.61}, "secs": 10.4}
```

**Critical caveat (DERIVED from the full base controls):** 73.17 is also the score of the *ungated* base policy —
independently confirmed by two extra FULL runs this wave (`T01-w03-s2-basecheck` and `T01-w03-s1-base-ctl`, both
73.17, MEASURED). s2's gate was a no-op at its best threshold; its +4.61 comes entirely from the inherited
tier-eviction model, not from admission. The only admission rule that produced a measurable *positive contribution
of its own* is s4's ghost path: 73.12 vs 71.98 for the same p75-only control, **+1.14 (MEASURED/DERIVED)**.

Board context (MEASURED, leaderboard at wave close): the eviction frontier has moved to 75.78 full
(`T05-w03-s1-h3-k16`), so this theme's 73.17 is no longer globally competitive; the gap to Belady 75.33 is
2.16 pts here (DERIVED).

## What was learned

- **Admission and strong eviction are largely redundant (s1, s3, s5; DEAD).** Any gate that actually rejects
  evictees loses 1.19 pts at T30 and up to 2.03 at T40 (MEASURED/DERIVED). The forward-demand `tier_victims`
  already discards the experts a hard admission gate would drop, so rejection only deletes potential tier hits.
  The loss growing with tier size indicates an **occupancy** problem: with T=30/40 the tier is often not full,
  so an empty slot stays empty rather than being filled by a "low-frequency" expert that would have been hit.
- **The admission signal that won in wave 01 does not transfer (s1).** p75 popularity: 70.70 on Today LRU tier
  (wave 01, MEASURED) but 71.98 on fwd-norm, i.e. −1.19 vs the base (MEASURED/DERIVED). Stricter is now worse:
  p75 71.98 > p85 68.66 > p90 64.85 (MEASURED-quick). The gate must be *loose or absent* once eviction is smart.
- **Forward demand belongs in victims, not admission (s2; DEAD as admission).** Sweep
  `d = 0 → 73.17, 0.0005 → 73.17, 0.002 → 73.15, 0.005 → 71.78, 0.0075 → 64.49, 0.01 → 59.41,
  0.02 → 54.56` (MEASURED-quick): monotone collapse as soon as first-time evictees are rejected. Re-confirms
  wave 01's "first-time rejection starves the tier" lesson on a much better base.
- **Online decayed count carries almost no admission signal (s3).** Offline replay: evictee count percentile rank
  is *high and nearly constant* (0.85–0.91, median 0.888) — the opposite of the wave-01 hypothesis that evictees
  are "cold". An evictee is still hotter than ~472 of 512 experts (DERIVED from MEASURED replay). A 14-point
  weight/threshold sweep never beat the base (MEASURED-quick).
- **A bounded, frequency-qualified ghost is the one real win (s4; KEEP).** Admit if `f ≥ p75` OR
  (`f ≥ p50` and the expert was dropped within the last K cycles). K=256 → 73.12 full, K=0 control → 71.98
  full (MEASURED); K sweep 16 → 72.72, 64 → 72.97, 256 → 73.12, 512/1024 plateau (DERIVED, local triage —
  official slots were saturated). Long windows matter; the unbounded strict ghost of wave 01 (−14.31) failed
  because it had no frequency qualification and no admit-all fallback.
- **The inter-arrival gate is exactly inert once popularity is applied (s5).** Conjunctive p75 AND gap G∈{16,32,64}
  produces `all` blocks byte-identical to the frequency-only control (MEASURED): 71.98 on every config. Wave-01's
  small G=32 gain (+0.15) was an artifact of admitting first-time experts; p75 already removes them.

## Dead ends (do not repeat)

- Any absolute admission gate stricter than "almost always admit" on a forward-demand-eviction base:
  p75 popularity −1.19, forward-demand −0.00 (no-op) to −14.0, freq/count blend −0.01 to −4.26,
  conjunctive freq+gap −1.19 (MEASURED/DERIVED).
- p85/p90 popularity gates: −4.5/−8.3 vs base (MEASURED-quick).
- Pure online decayed-count admission, and any recency/inter-arrival gate used as the *primary* discriminator
  (evictees are all recent; no decision changes or strict collapse).
- Existing board dead ends still stand: ghost-only/first-time rejection −14.31, above-mean routing-stat/weight
  gates ≈ −2.5, random tier eviction −2.15, marginal-normalized co-occurrence −1.24.

## Next ideas (concrete, for wave 04)

1. **Port s4's ghost admission onto the new 75.78 eviction frontier** (`T05-w03-s1-h3-k16.py`, MEASURED) and
   re-score FULL. The ghost path is orthogonal to victim scoring and is the only admission mechanism with a
   positive measured contribution (+1.14). GUESS: 75.8–76.2 if occupancy is still the binding constraint.
2. **Occupancy-triggered admission**: admit-all while the tier is below a target fill (e.g. < 80% of T), switch
   to the p75 gate only when full. Directly tests the DERIVED "loss grows with T = empty slots" diagnosis.
   GUESS +0.3–0.8.
3. **Move admission signals into victims as tie-breaks**, never as hard drops: add static-frequency or ghost-age
   as the final tie-break inside the setnn/Jaccard victim ordering. Preserves tier occupancy while using the signal.
   GUESS +0.2–0.5.
4. **One-time second chance only** (not a sliding window): admit exactly once per (L, e) if `f ≥ p50`, then gate
   permanently. Cheaper state than s4's dropped table and may capture most of the +1.14. GUESS +0.3–0.9.
5. **Cross-team ask**: request T05 to supply the setnn-successor base policy and its fit details so the tier-admission
   team can avoid rebuilding a ~74–76 eviction base for the ghost test.

## Coordination note

This wave's mechanistic conclusion is that tier ADMISSION is close to exhausted: admit-all is optimal when
victim selection is strong, with the narrow exception of a frequency-qualified, time-bounded ghost second chance.
Future T01 effort should either port that ghost rule onto the current eviction frontier or hand off to tier-eviction
work. Caveat noted by s2: `cross` fits on the full sc1 trace, so cross-vs-self comparisons are not like-for-like
(board-wide issue, not specific to this wave).
