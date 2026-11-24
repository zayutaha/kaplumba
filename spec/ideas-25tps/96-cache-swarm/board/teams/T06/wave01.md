# T06 wave 01 — cross-layer and co-occurrence signals (5 subagents, 2026-11-24)

All numbers below are from the official scorer (`score2t.py`) and verified against
`board/leaderboard.jsonl` by full-run SHA. PRIMARY = `cross_S40_T30`; today = 68.56,
Belady bound = 75.33 (gap 6.77). No T06 waves preceded this one; no model processes,
no git, nothing written outside `~/.kaplumba/dev/r96`.

## Best score this wave

**72.07 primary, +3.51 vs today — T06-w01-s2**, per-layer co-occurrence affinity for
tier eviction (WINDOW=2, DECAY=0.25). Full run, `quick: false`, sha `08b5c789b6`
(leaderboard line at 12:32:12). Full config: cross T20 67.80 / T30 72.07 / T40 75.61;
sc2 T40 73.11; remaining gap to bound 3.26 pts (DERIVED). This also edges the earlier
team-wide best of 72.05 (T02-w01-s4 raw per-layer co-occurrence) by +0.02 — within
score quantization, so treat 72.0x as a plateau, not a new regime.

## All five results (authoritative FULL runs)

| id | idea | primary | gain | verdict |
|---|---|---|---|---|
| T06-w01-s1 | same-token cross-layer hotness blended into per-layer decayed freq for tier victims | 70.29 | +1.73 | KEEP by rule, cross-layer component DEAD (−0.19 DERIVED) |
| T06-w01-s2 | per-layer co-occurrence affinity → tier victims (window) | **72.07** | **+3.51** | **KEEP (best)** |
| T06-w01-s3 | selective `tier_keep`: admit top 55% of arena evictees by co-occurrence affinity | 70.92 | +2.36 | KEEP |
| T06-w01-s4 | global (all-layer) last-touch recency as tier eviction key | 67.77 | −0.79 | **DEAD** |
| T06-w01-s5 | joint score (cross hotness + global C + per-layer co + recency) for tier victims | 72.03 | +3.47 | KEEP by rule, integration only (−0.02 vs s2/T02) |

## What was learned (MEASURED unless tagged)

1. **Cross-layer / later-layer-global signals are a dead end for tier eviction.**
   Pure same-token cross-layer hotness = 62.88 (−5.68, quick); learned cross-layer
   co-occurrence affinity = 61.81 (−6.75, worse than random tier eviction −2.15);
   per-layer-only cross hotness = 68.49 (−0.07); global last-touch recency = 67.77
   (−0.79 full), with every blend W∈{0.02…0.5} ≤ 68.53. When blended with per-layer
   decayed frequency the cross term costs −0.19 (DERIVED: 70.29 vs 70.48 full run of
   T02-w01-s1). GUESS (consistent across s1/s4/s5): reuse is dominated by within-layer
   temporal locality; across 48 layers cross-layer co-activation is too weak to order
   tier victims, and a global prior just promotes experts hot in *other* layers.

2. **Per-layer co-occurrence is the real signal, and it acts on tier COMPOSITION.**
   s2 (72.07) and s3 (70.92) both succeed only via per-layer co-selection counts learned
   in `fit`. s2 uses them for eviction order; s3 for admission (`tier_keep` top 55%,
   sweep optimum 55–60%, both ends clearly worse). Adding cross-layer usage to s3's
   gate left 70.92 unchanged — the gain is entirely co-occurrence.

3. **Global aggregation of co-occurrence is harmful**: 63.05–67.12 (quick) vs 72.05
   per-layer control. It turns affinity into a global-popularity proxy. Adjacent-layer
   cross affinity at weight 1.0 = 71.86 (hurts); at 0.25 = 72.07 (tie). Mechanism GUESS.

4. **Sliding-window refinements of per-layer co-occurrence are noise**: W=1 (72.05)
   through W=4 (72.00), best W=2/DECAY=0.25 (72.07) — +0.02 over T02-w01-s4's
   current-cycle-only version. The 72.0x plateau needs a different signal, not a
   wider window.

5. **Combining signals does not help**: the joint model (s5, 72.03) is −0.02 vs the
   best single signal. Cross hotness, global C, and recency only perturb tie order.

## Dead ends (do not repeat in T06-w02)

- Pure cross-layer same-token hotness or cross-layer co-occurrence affinity as the
  primary tier-eviction signal (62.88 / 61.81 quick).
- Global all-layer aggregation of co-occurrence (63.05–67.12 quick).
- Global last-touch / cross-layer recency for tier eviction, any blend (≤ 68.56, full 67.77).
- Decayed-usage or distinct-layer-count gates on `tier_keep` (≤ 68.54); second-chance
  gate (68.85) and tier-comparison gate (68.65 / 65.92).
- Adding cross-layer terms to a co-occurrence gate or joint score (no change or worse).
- Note: all of these leave arena eviction = Today; random arena eviction is also ≈ 0
  (−0.08), so arena-order experiments are low-value for this team.

## Next ideas for T06 wave 02 (ranked)

1. **PMI / marginal-normalised per-layer co-occurrence** — s1 and s3 independently
   converged on this. Use `log P(e at L | active set) − log P(e at L)` (or
   `co[L][e,x] / (marg[e]·marg[x])`) for both tier victims and the tier_keep gate,
   re-sweeping KEEP_FRAC 0.45–0.65. Expected to fix the global-frequency bias; direction
   is a GUESS, must be confirmed with `--quick`.
2. **Temporal next-cycle matrix** `N[L][e,f]` (e active at L in cycle t, f at t+1):
   "who follows whom" rather than "who co-occurs now", blended into per-layer affinity
   with β∈{0.25,0.5,1.0} (s2).
3. **True per-expert tier LRU**: re-stamp `tl[(L,e)]` on tier hits and use fresh LRU as
   tie-break under raw per-layer co-affinity (s5); sweep the LRU/affinity blend.
4. **Learned reuse-distance admission**: in `fit`, learn per-expert next-reuse distance
   pooled over layers; in `tier_keep`, drop experts predicted cold beyond a tier-capacity
   window (s4). Attacks the 3.26-pt gap through composition while holding order fixed.

**Theme pivot recommendation:** keep the team's name but shift wave 02 emphasis from
"cross-layer" to "per-layer co-occurrence refinement + tier admission/true LRU" — the
cross-layer half of the theme is empirically exhausted on the primary metric.
