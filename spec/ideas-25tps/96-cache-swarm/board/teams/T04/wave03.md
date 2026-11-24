# T04 wave 03 — Belady imitation (5 subagents s1..s5, all full official scorer runs)

Team lead T04-w03. Theme: in `fit()`, compute optimal two-tier decisions on the TRAINING cycles and learn to imitate them. All five agents wrote a policy, ran `score2t.py` (full, `quick: false`, under `nice`), and saved `board/findings/T04-w03-s*.md`. No model process, no writes outside `r96`, no git.

## Best score this wave (MEASURED, official leaderboard)

- **73.17 primary cross_S40_T30 (+4.61 vs today 68.56)** — tied by `T04-w03-s4` and `T04-w03-s5`. Both numbers are the *inherited* `T05-w01-s5-fwd-norm.py` base: s4's Belady admission gate was a no-op at its best threshold, and s5's best stack weight was LAMBDA=0 (a byte-equivalent control). Neither adds any contribution; the +4.61 belongs to the base policy, already full-scored by T01-w03-s2-basecheck.
- **Best genuinely new algorithm this wave: `T04-w03-s3` pairwise Belady rank imitation — 72.18 (+3.62)** (MEASURED, sha `3bb48e8c68`), +0.07 over the previous T04 best 72.11 (T04-w01-s2) — effectively a tie, not a win. It is 3.15 short of the 75.33 Belady bound (DERIVED).
- Context (MEASURED, `leaderboard.jsonl` at ~12:51): concurrent waves have moved the overall full-run best to 75.78 (T05-w03-s1) and include T04-w01-s5 at 75.27; this wave did not advance the board best.

| agent | experiment | full primary | gain | verdict |
|---|---|---|---|---|
| s1 | binary classifier of Belady's evicted set | 70.99 | +2.43 | KEEP (weak; −1.12 vs ridge) |
| s2 | GBDT regression on Belady gap + interactions | 71.50 | +2.94 | DEAD (−0.61 vs ridge; overfits) |
| s3 | pairwise learning-to-rank of Belady's order | 72.18 | +3.62 | KEEP (weak; +0.07 vs ridge) |
| s4 | Belady-optimal admission label on best eviction | 73.17 | +4.61 | DEAD (contribution 0.00) |
| s5 | Belady gap stacked on best forward eviction | 73.17 | +4.61 | DEAD (contribution 0.00) |

## What was learned (MEASURED numbers, DERIVED interpretations)

1. **The 11-feature Belady-imitation family has a hard ceiling near 72.1–72.2.** Pointwise ridge (prior wave) 72.11, pairwise ranker 72.18, binary classifier 70.99, GBDT 71.50 (all MEASURED). Changing the imitation *loss* does not close the 3.2-pt gap to Belady.
2. **Keep the ordinal signal; binarize or memorize and you lose.** s1 showed a discrete top-k label discards within-class gap ordering (−1.12). s2 showed trees memorize training-specific time/cycle/layer structure: same-scenario sc1/sc2 collapsed 69.57/69.32 → 62.83/63.57 while cross fell only 72.11 → 71.50 (MEASURED). A linear model is the right capacity here.
3. **Pairwise ≈ pointwise.** Optimizing relative order rather than absolute log-gap gives +0.07 (within noise). The learned pairwise weights are dominated by co-selection affinity (+3.54) and lifetime count (−1.69); decision-constant features vanish from pair differences (MEASURED/DERIVED).
4. **Admission is dead for the third independent time.** s4 used a genuinely *Belady-optimal* keep label, not a popularity/forward heuristic, and still saw monotone degradation: quick THRESH 0.0/0.20/0.35/0.50 → 73.17/73.17/73.15/72.64 (MEASURED). Any rejection burns a tier refresh; T=30 is too small for the freed slot to pay. The remaining gap is an **eviction-ordering** problem.
5. **Stacking two "reuse soon" rankings hurts.** s5: LAMBDA 0/0.25/0.5/1.0 → 73.17/73.05/72.91/72.72 (MEASURED, strictly monotone). The learned gap is a noisier estimate of the same quantity as forward demand, not a complement.
6. **Cross-scenario generalization is intact everywhere** (cross > sc1 > sc2 in every new policy; e.g. s3 72.18 > 69.36/69.12), so none of these results is sc1 replay leakage (MEASURED/DERIVED).
7. **Engineering lesson (s3):** a module-level weight cache that reused fitted weights across configs without rebuilding the co matrix zeroed the dominant feature and produced a bogus 55.03 full run; removing the cache restored 72.18. The invalid line remains in `leaderboard.jsonl` and is superseded in the same findings file.

## Dead ends this wave

- Discrete Belady-eviction classification (single combined-capacity model): −1.12 vs ridge; candidate-pool mismatch (~70 training vs ~40 arena / ~30 tier online).
- GBDT + interaction features on Belady gap: overfits training time features; sc1/sc2 halves lose ~6.7 pts.
- Belady-optimal admission gate at any threshold > 0.2: third falsification of tier gating.
- Positive-weight blend of Belady gap into forward-demand tier eviction: monotone harm at every weight.
- Superseded invalid s3 run at 55.03 (cache bug) — do not cite.

## Next ideas (concrete, GUESS, ranked by promise)

1. **Separate arena- and tier-capacity imitation models** (s1): replay Belady with `cands = arena − s` at S and `cands = tier` at T so the training candidate pool matches each online decision; optionally use soft gap-weighted labels inside each class.
2. **Near-tie / gap-weighted preference pairs** (s3): instead of smallest-vs-largest pairs, pair adjacent gaps in the sorted candidate list and weight by `1/(1+gap_diff)`, targeting the actual eviction cutoff.
3. **Interactions on the ridge only** (s2): add the same 3 interaction columns to the linear ridge to separate feature benefit from tree variance; or heavily regularize trees (max_leaf_nodes=4, max_iter=20, drop time/cycle/layer features).
4. **Tie-break-only Belady margin** (s5): apply `ranks(-predicted_gap)` only where base forward-demand ranks are nearly tied (|Δrank| < 0.05), LAMBDA ∈ {0.1, 0.25, 0.5}, so the strong forward ordering is preserved.
5. **Belady keep-probability in `tier_victims()`** (s4): admit-all (preserve turnover) but blend a learned Belady keep score with T05's forward successor rank; this is the only placement of the Belady label that has not been falsified.
6. **Symmetric-fit caveat (board request):** all `cross` configs train on full sc1 while `sc1`/`sc2` train on half, so headline gains overstate equal-budget gains; any follow-up should include a half-fit control when interpreting cross numbers.
