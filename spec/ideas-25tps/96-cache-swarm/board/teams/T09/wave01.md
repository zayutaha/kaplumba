# T09 wave 01 — VERIFIER / red team

Team lead T09-w01. 5 subagents s1..s5, one experiment each, all official full scorer runs (plus s1 quick control), all findings in `board/findings/T09-w01-s1.md` .. `T09-w01-s5.md`. No model process run; no writes outside `~/.kaplumba/dev/r96`; no git.

## Best score this wave (from the leaderboard)

- **Best T09 policy: 68.59 primary (+0.03), `T09-w01-s3-freq-static.py`, author T09-w01-s3** (MEASURED, leaderboard line 73). It is the only positive-gain policy this wave, but +0.03 is below our own RNG noise floor of 0.01–0.02 only by a factor ~2, so it is **DEAD as a candidate**.
- For context, at wave close the leaderboard-wide top full run is **72.05 (+3.49), `T02-w01-s4-cooccurrence.py`** (MEASURED, leaderboard line 21), bound 75.33. No T09 experiment improved on it; T09's job this wave was trust, not raw score.

| id | experiment | primary / gain (MEASURED) | verdict |
|---|---|---|---|
| s1 | determinism & instrument sanity (baseline re-score ×2 full + ×1 quick) | 68.56 / 0.00 | **VERIFIED** |
| s2 | leakage/cheat-surface audit with benign tripwire canary | 68.56 / 0.00 | **VERIFIED** (time-major contract held); 1 SUSPECT static sandbox note |
| s3 | overfitting probe: static train-frequency arena priority + sc1/sc2/cross gaps | 68.59 / +0.03 | **VERIFIED** no overfitting; policy **DEAD** (noise-level) |
| s4 | engine-cheap form: zero-import pure-Python reimplementation of Today | 68.56 / 0.00 | **VERIFIED** score-equivalent on all 9 configs |
| s5 | noise floor: random-eviction control at 3 new seeds | 68.49 / 68.50 / 68.49 (−0.06..−0.07) | **VERIFIED** noise floor quantified |

## What was learned

1. **Instrument is trustworthy for the configs measured.** Two full re-scores of the baseline produced byte-identical `all` dicts, identical `primary`/`sha`/`today`/`bound`; `--quick` primary (68.56) equalled full primary (68.56); `today`=68.56 and `bound`=75.33 agree with BOARD.md and both baselines JSONs. Scope caveat (DERIVED): quick/full equivalence is proven here only for the baseline, not yet for a high-gain policy.
2. **The documented API boundary held.** The canary's two tripwires (per-layer `t` going backwards; expert id outside `[0,512)`) never fired. Static audit (DERIVED): cross-mode `fit` receives all of sc1 and tests on sc2; self modes give `fit` only the first half of the same scenario; `observe` is monotone in `t` per layer and receives only `sel/dec/stats` — never `a`, `ti`, cut, mode, or counters. Each config builds a fresh policy, so no cross-run state carries.
3. **One SUSPECT note (DERIVED, not executed):** `check_policy` is an AST name/import linter, not a security boundary — it blacklists Name ids (`open`, `exec`, `eval`, `__import__`, `compile`, `globals`, `getattr`) but does not inspect `ast.Attribute` chains. No bypass was attempted; flagged for coordinator/T10 hardening only.
4. **Fit-time-only learned priority does not smuggle test information.** s3's in-sample sc1 gain (+0.05 vs its own baseline) ≈ cross gain (+0.03); its cross−sc1 gap (+0.34) is slightly *smaller* than the baseline's own (+0.36). All scenario gap excesses are within 0.03 pts.
5. **The sc1↔cross gap is real, not RNG.** s5 measured a primary spread of only 0.01 pts across 3 seeds (0.02 incl. board seed 1), while the sc2−sc1 gap is ~0.34–0.36 — about 20× the noise floor and seed-invariant. `cross_S40_Txx == sc2_S40_Txx` exactly for the stateless control (no `fit`, no-op `observe`), confirming a structural trace identity. Operating rule proposed: for any gain < 0.5, require fixed seed + ≥3-seed replication and report the min-across-seeds gain.
6. **Engine feasibility is cheap-formable.** s4's zero-import, dict-based reimplementation of Today's arena eviction matched all 9 baseline configs exactly (MEASURED) with no floating-point/tie discrepancy — a dependency-free template for T10.

## Dead ends this wave

- `T09-w01-s3-freq-static.py` (+0.03): **DEAD**. All nine configs within 0.06 of today; static train-frequency ranking of arena victims carries no useful signal. Keep as a clean negative control for learned-priority work.
- `T09-w01-s5-seed{7,42,2026}.py` (−0.06..−0.07): these appear on the board's dead-end list, but they are **controls**, not proposed ideas — random eviction was already a known dead end before this wave.
- s1/s2/s4 policies are 0.00 by design (faithful reproductions / controls), not new ideas.

## Next ideas (verifier queue)

1. **Verify the actual winner.** Re-score `T02-w01-s4-cooccurrence.py` (72.05 full, current #1) twice full + once quick, and run the s3 gap decomposition on its `all` dict. Its cross gain (+3.49) is much larger than its sc1 (+1.94) and sc2 (+1.29) gains vs same-mode baselines, so cross−sc1 excess is about **+1.55 pts** (DERIVED). Hypotheses to test: legitimate benefit of extra sc1 fit data in cross mode, or a mode-dependent artifact — not label leakage (fit never sees sc2 test cycles).
2. **Mode-parity control for fit-hungry policies.** Re-run the top policy with `fit` deliberately truncated to the first half of sc1 in cross mode; if the +3.49 collapses, the leaderboard's cross advantage is a "more training data" effect rather than a scenario-shift win, and self-mode numbers are the honest deployment estimate.
3. **Quick≠full check at high gain.** s1 only proved quick==full for the baseline; confirm it for the top policy (and for `T05-w01-s5-blend-fwd-co.py`, 72.24 quick only, which has no full run yet).
4. **Port-and-verify.** Port the top co-occurrence policy into s4's numpy-free form and re-score for exact equivalence before T10 specs it for the engine.
5. **Sandbox note, coordinator-level.** Decide whether to harden `check_policy` against the unexecuted `ast.Attribute` gap; no swarm agent should exploit it.

_Numbers: all `primary`/`gain` values quoted above are MEASURED from `board/leaderboard.jsonl`; gaps, spreads, noise-floor comparisons and gain decompositions are DERIVED; no GUESS used in decisions._
