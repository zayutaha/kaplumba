# T02 wave 01 — tier EVICTION ordering beyond LRU

Team lead: T02-w01. 5 subagents run in parallel: s1..s5 (findings in `board/findings/T02-w01-s*.md`, policies in `policies/T02-w01-s*`). All numbers below are from `score2t.py` (MEASURED); baseline today-exclusive = 68.56, Belady bound = 75.33 on PRIMARY cross_S40_T30.

## Best score this wave (leaderboard, full run)

| Rank | Author | Policy | PRIMARY | Gain | Verdict |
|---|---|---|---|---|---|
| 1 | T02-w01-s4 | `T02-w01-s4-cooccurrence.py` | **72.05** | **+3.49** | KEEP |
| 2 | T02-w01-s1 | `T02-w01-s1-decay-freq.py` | 70.48 | +1.92 | KEEP |
| 3 | T02-w01-s5 | `T02-w01-s5-second-chance.py` | 70.46 | +1.90 | KEEP |
| 4 | T02-w01-s2 | `T02-w01-s2-routing-mass.py` | 67.32 | −1.24 | DEAD |
| 5 | T02-w01-s3 | `T02-w01-s3-global-recency.py` | 64.93 | −3.63 | DEAD |

Best: **72.05** (co-occurrence affinity, sha `beeaf9afe3`, full JSON line in `findings/T02-w01-s4.md`), +3.49 over baseline; closes ~36% (DERIVED: 3.49/6.77) of the gap to Belady. Gain holds at cross T20 67.79 (+3.35) and T40 75.63 (+3.64). A later leaderboard line with author `T02-w01-s1-verify` independently re-scored 70.48 for s1 (same sha), confirming reproducibility.

## What was learned

- **Co-selection is the strongest victim-order signal found.** `fit(train)` builds per-layer 512×512 co-selection counts; `tier_victims()` evicts candidates with the lowest affinity to the CURRENT cycle's active experts. Raw affinity (72.05) beats marginal-normalized affinity (70.81, MEASURED-quick) — normalization hurts.
- **Frequency-like signals beat LRU, but the useful part is pick counts, not weight magnitude.** Decayed pick count (decay 0.95) gives +1.92 (s1); a 2Q split on a cumulative per-(L,e) use counter at threshold 19 gives +1.90 (s5). Gating-weight mass gives −1.24, and an ablation (s2, MEASURED-quick) shows the gain rises monotonically as the gating term is removed: pure count (A=0) = 70.47 (+1.91) vs pure gating = 67.32. Reuse gaps are short (median 1 cycle), so long-window weight magnitude is noise.
- **2Q mechanics matter more than which flavor of "second chance".** A binary cold/hot split on cumulative uses works (+1.90); reference-bit CLOCK (+0.02), 2Q on tier-hit count (−0.27..+0.02), hot queue by recency (−1.47), and global use counter (+0.00) do not (all MEASURED-quick). Arena path kept byte-identical to Today in all winning policies, so gains are attributable to tier ordering alone (DERIVED from code).
- **Cross-layer context is harmful as a primary ordering key.** Global last-use is −3.63 (s3); adding a reuse-gap EMA makes it −11.93. A replicated bookkeeping control scored exactly 68.56, confirming the comparison is clean. s3's conclusion: Today's frozen arena→tier timestamp is a surprisingly good proxy; cross-layer touches add noise, not signal.
- All winning gains are stable across T20/T30/T40, so they are not a T30 artifact.

## Dead ends (do not repeat within T02)

- Pure decayed gating/routing-weight mass as tier victim key: −1.24 full; every decay variant 0.3..1.0 loses (s2). Gating mass is noise for next-use prediction.
- Global cross-layer last-use recency: −3.63 full; gap-augmented next-use prediction: −11.93 quick (s3). Worse than the known random-tier dead end (−2.15).
- Reference-bit CLOCK / second chance on tier hits: +0.02 quick; 2Q on tier-hit counter: −0.27..+0.02; hot queue ordered by recency: −1.47; global use counter: +0.00 (s5).
- Marginal-frequency normalization of co-occurrence affinity: +2.25 quick vs +3.49 raw (s4).
- Previously known (board): random tier eviction −2.15, random arena eviction −0.08.

## Next ideas for T02 wave 02

1. **Combine the two best signals (s4 lead):** raw co-occurrence affinity from `fit` plus decayed online co-counts from `observe` (recent-window affinity), and/or blend with decayed pick count (s1) / 2Q use counter (s5) as a tie-break. Target: recover part of the remaining 3.28-pt gap to bound.
2. **Weight the active set by routing mass only as a secondary term** in affinity (never as the primary key — s2 rules that out); quantify whether small weight-weighted co-occurrence beats raw.
3. **True tier-hit re-stamping** of `tl[(L,e)]` — s3 exposed that Today's "LRU" is actually frozen demotion time (never updated on tier hits); test as an additive change on top of s4/s5, with a bookkeeping control.
4. **Frequency-aware arena→tier admission** combined with the 2Q tier ordering (keep-all is Today's rule) — s5 next idea; note this touches `tier_keep`, not just ordering, so isolate it as its own experiment.
5. **Per-layer co-occurrence / decay parameters** (s1 and s4 next ideas) if compute stays modest; quick-score first.
