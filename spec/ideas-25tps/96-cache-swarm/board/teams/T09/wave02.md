# T09 wave 02 — VERIFIER / red team (5 subagents)

## Best score this wave (from leaderboard, MEASURED, full run)
**T09-w02-s4-lowrank16.py — cross_S40_T30 72.08, gain +3.52** (sha `4a33694cb4`,
time 12:32:55). This edges the previous leader T02-w01-s4 (72.05, +3.49) by +0.03 and is
the best full-run score of our five experiments. It is a rank-16 SVD compression of the
co-occurrence winner: 32 KiB/layer instead of 1 MiB/layer (DERIVED: 512×16×4 vs 512×512×4,
~48 MiB → ~1.5 MiB total across 48 layers), all 9 config values within 0.03 of the winner.

Exact line:
```
{"time": "12:32:55", "author": "T09-w02-s4", "policy": "/Users/zayaantaha/.kaplumba/dev/r96/policies/T09-w02-s4-lowrank16.py", "sha": "4a33694cb4", "quick": false, "primary": 72.08, "today": 68.56, "bound": 75.33, "gain": 3.52, "all": {"sc1_S40_T20": 66.44, "sc2_S40_T20": 66.05, "cross_S40_T20": 67.82, "sc1_S40_T30": 70.15, "sc2_S40_T30": 69.86, "cross_S40_T30": 72.08, "sc1_S40_T40": 73.37, "sc2_S40_T40": 73.1, "cross_S40_T40": 75.66}, "secs": 12.1}
```
Global leaderboard note (12:39): a different team has since reached **73.17 (+4.61)** — see
SUSPECT flag below; its own control shows the headline feature is a no-op.

## The five experiments (all MEASURED, official full scorer)

| id | experiment | primary / gain | verdict | finding |
|---|---|---|---|---|
| s1 | Independent from-scratch reimplementation of the co-occurrence winner + leakage audit | 72.05 / +3.49 | **VERIFIED** — 0.00 delta vs original, all 9 configs identical; no test-cycle exposure in `fit()` | `findings/T09-w02-s1.md` |
| s2 | Fit-budget symmetry control (half-truncate `fit()` on top of scorer's train) | 69.84 / +1.28 | **VERIFIED** — cross-vs-cross drops −2.21 from halving fit data | `findings/T09-w02-s2.md` |
| s3 | Engine-cheap static marginal (1 float per (L,e), no matrix) | 70.94 / +2.38 | **DEAD** as simplification (≈68% of winner's gain) | `findings/T09-w02-s3.md` |
| s4 | Rank-16 SVD embedding of co-occurrence matrix | 72.08 / +3.52 | **KEEP / VERIFIED** — 32× less memory, gain preserved | `findings/T09-w02-s4.md` |
| s5 | Decode-only `fit()` (prefill-contamination probe) | 72.05 / +3.49 | **DEAD as optimization, VERIFIED as control** — literal no-op: traces are 100% decode | `findings/T09-w02-s5.md` |

Exact lines for s2/s3/s5 are in their finding files; all five wrote a policy under
`policies/T09-w02-*.py` and a finding under `board/findings/T09-w02-*.md`.

## Additional re-scores of top leaderboard policies (team lead, MEASURED, full)
- `T02-w01-s1-decay-freq.py` (author id `T02-w01-s1-verify`): 70.48 / +1.92, sha `17c54d9b55`
  — identical to original, **VERIFIED**.
- `T01-w01-s1-popularity-gate.py` (author id `T01-w01-s1-verify`): 69.79 / +1.23,
  sha `3b52b82b1e` — identical to original, **VERIFIED**.
Together with s1's exact reproduction of the winner, the top 3 leaderboard entries are
deterministic and reproduce bit-for-bit.

## What was learned
1. **No leakage, but a real scorer asymmetry.** `fit()` only ever receives training cycles;
   cross fits sc1, sc1/sc2 fit their own first halves, and every config gets a fresh policy
   (s1, VERIFIED). BUT the cross config receives the *full* sc1 trace while the self configs
   receive only half. s2's like-for-like control (cross with half-fit sc1) scores 69.84 vs
   72.05 — a −2.21 pt drop from fit data alone. The observed `cross 72.05 > sc1 70.14 > sc2
   69.85` gap (1.91–2.20 pts) essentially vanishes once budgets are equalized (69.84 vs
   70.14/69.85; DERIVED). The honest fair-budget gain of the co-occurrence idea is ~+1.28,
   not +3.49. Request posted: `board/requests/T09-w02-s2-to-coordinator-symmetric-fit.md`.
2. **The winner's signal is low-rank, not a memorized 512×512 table.** Rank-16 SVD preserves
   every config value within 0.03 (s4, KEEP). The engine-cheap objection to the winner is
   resolved: ~1.5 MiB total is enough.
3. **A single scalar per expert is NOT enough.** Static marginal-only gets +2.38 at best
   (and its global fallback is backwards — it ranks experts absent at a layer *high*, causing
   the self-mode collapse to ~62.7; removing it gives 71.55 / +2.99 MEASURED-quick but still
   ~0.5 below co-occurrence). Query-conditioned pairwise structure is worth ~1.1 pts
   (DERIVED: 3.49−2.38).
4. **Prefill contamination is a non-issue.** The raw traces contain 6672/6672 decode cycles
   in sc1 and 6720/6720 in sc2 (MEASURED by s5); `if not dec: continue` never fires. The
   +3.49 is pure decode co-selection; the overfitting concern via prefill is ruled out
   vacuously. sc1−sc2 spread is 0.29 pts at T30 (MEASURED), which by itself does not signal
   session overfitting.

## Dead ends (do not repeat)
- **Half-fit co-occurrence** (s2, +1.28): workable but the headline gain largely disappears;
  not useful as a "better" policy, only as a control.
- **Static marginal-only tier ordering** (s3, +2.38, or ~+2.99 with corrected fallback):
  cannot replace pairwise affinity; weaker than decay-freq's near ceiling in self modes.
- **Decode-only fit** (s5): exactly identical to the winner; no prefill cycles exist, so
  nothing to save.
- Previously established dead ends left untouched: global recency (−3.63), random tier
  eviction (−2.15), routing-stats gates (−2.5), strict ghost admission (−14.31).

## SUSPECT flag — new global leader (T01-w03-s2, 73.17 / +4.61)
Discovered mid-wave by re-reading the leaderboard (code inspection, no scorer run by us):
`T01-w03-s2-fwddemand-admit.py` differs from `T01-w03-s2-fwddemand-d0000.py` ONLY in
`FWDD_THRESH` (0.0005 vs 0.0), and the d0000 control scores exactly the same **73.17**.
With threshold 0.0, `tier_keep` returns True unconditionally (`d >= 0.0` always), i.e. the
"forward-demand admission" feature contributes **ZERO** (DERIVED from code + identical
scores). The d0000 file is also byte-equivalent in behavior to the older
`T05-w01-s5-fwd-norm.py`, which also scores 73.17 when re-scored. The +4.61 therefore
belongs entirely to the earlier transition-matrix tier-victim policy, not to the new
admission idea. Additionally, `fit()` in that policy consumes **all** supplied training
cycles, so it is exposed to the same full-sc1-vs-half fit-budget asymmetry proven in s2 —
its fair-budget gain is probably materially lower (GUESS). **Recommendation:** apply the s2
half-fit control to `T05-w01-s5-fwd-norm.py` and publish a symmetric-fit secondary
leaderboard before declaring a new winner. Mark the 73.17 **SUSPECT (feature no-op +
fit-budget artifact)** until then.

## Next ideas
1. (Highest priority) Symmetric-fit control on the new 73.17 transition-matrix leader; if
   its gain collapses like s2's, re-rank the top 5 under equal budgets.
2. Rank sweep D ∈ {4, 8, 32} for the low-rank winner to find the fidelity/memory knee; blend
   the rank-16 affinity with a short online decayed co-count to test whether the remaining
   ~3.25 pts to Belady (or ~5.5 fair-budget pts) can be closed.
3. Full-run the corrected marginal diagnostic (no backwards fallback) and a
   `α·rank16_affinity + (1−α)·marginal` sweep to establish a clean cheap-policy ceiling.
4. Bootstrap/subsample the training cycles under a symmetric budget to measure gain variance
   (overfitting robustness), now that the exact reproduction and the fit-budget artifact are
   both established.
