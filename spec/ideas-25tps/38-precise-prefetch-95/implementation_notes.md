# implementation notes — 38

## 2026-11-15 implementer
- Engine worktree ~/.kaplumba/dev/wt-precise (branch agent/precise from agent/latetrace 6c43173 = agent/stack + spec36 trace fields). Build `make -j8` (~2 min cold). Harness bench/ssd_run.py = spec36 copy, port 18971, + prod env (KEEP_LANE, IDLE_REPLAY, LOOKAHEAD_REUSE_DOWN, SLOTS_BY_LAYER=optimal).
- Existing infra found: SPLASH_MOE_TRACE routes.jsonl (+ SPLASH_EXPERT_PREDICTOR_TRACE baseline-router scores), ExpertOracle (SPLASH_EXPERT_ORACLE_ROUTES/PREFETCH: clairvoyant, diagnostic upper bound), lookaheadCompare (PARTIAL=log precision per depth).
- R1 capture added: runtime/model/PreciseTrace.hpp, env SPLASH_PRECISE_TRACE=<path>, binary records X (exact routes/row), E (per-exact-expert class resident/source-ready/predicted-late/unpredicted), P (each depth's prediction routes+weights+fp16 full router scores), I (issued plan). Off => one static load.
## Offline eviction-side next-use predictors (coordinator extras (2),(3),(5)), ~/.kaplumba/scratch/r38/sim38.rb, evidence/sim38-evict.tsv
Held-out hit %, 93 slots/layer, baseline lrup (LRU+current-batch protection) 76.74 on both traces; Belady 87.5.
| policy | trace-b0 | trace1k |
| (2) prefill-topic prior (never routed in prompt => evict first) | 75.44 | 75.82 | WORSE (-1.3/-0.9)
| (3) co-activation partner score (sum co-counts with current batch / (1+freq)) | 77.37 | 77.59 | +0.63 / +0.85
| (5) hazard idle gap>N (N=20/50/100/200, evict least-freq among overdue) | 73.7/74.2/76.9/77.0 | 74.1/74.6/77.2/77.0 | best +0.25/+0.43 at N=100-200; short N hurts
| (2)+(5)N=50 | 72.5 | 73.2 | worse
| (2)+(3) | 76.18 | 76.65 | worse than (3) alone
Verdict: only (3) co-activation helps (+0.6..0.9 pt, ~3% fewer misses); nothing approaches Belady 87.5. Eviction cannot reach 95; consistent with spec 37.

## R1 capture + R2 predictor bake-off (offline, held-out = second half of cycles; analysis scripts copied to evidence/)
Capture: wt-precise 9a43c84.. (SPLASH_PRECISE_TRACE binary, records X/E/P/I with ns clock + residency bitmaps). Raw data (280 MB each) stays in ~/.kaplumba/scratch/r38/cap{1..5}.
Parser ptparse.py; cap4 = baseline prod config (1024 sampled tok seed 42, 607 cycles, 15.5 tok/s), cap3 = LOOKAHEAD_DEPTH=3 capture (depth 2/3 predictions; no bitmaps/ns, results only below).
Live baseline (cap4, E-classes validated against status counters: routed 466,985 vs 466,985; resident hits within 0.3%):
 resident(compute-ready) 81.1%, source-ready 5.4%, late-correct 7.9%, unpredicted 5.6%; no-wait (resident+source-ready) 86.5%.
 issued spec experts/cycle ~159, precision 0.630, recall of nonresident-needed 0.704; MB/token demand 83.9 + spec 128.9 = 212.8 (unused spec 39.9).
 Needed non-resident experts: ~150/cycle (~120 MB/token at 1.4 MB/expert) = the byte floor at today's cache.
Byte arithmetic: hit_nowait = 0.80 + 0.20*R_timely. 95% needs R_timely >= 0.75; bytes/token = needed(120) + waste.
Predictors (precision/recall of nonresident-needed, depth 1, held-out):
| predictor | issued/cyc | precision | recall | notes |
| engine today (sum weight+100, limit 10) | 151-159 | 0.63 | 0.70 | live I lists |
| softmax max-prob threshold only | 144 | 0.65 | 0.63 | WORSE recall than engine; thresholds alone do not help |
| GBM (11 features) | 157 | 0.67-0.71 | 0.75-0.76 | not engine-feasible |
| logistic scorer (engine-implemented) th .25 | 161 | 0.649 | 0.759 | |
| logistic th .30 | 144 | 0.694 | 0.727 | |
| logistic th .35 | 131 | 0.730 | 0.695 | same recall as engine, -36% waste |
| logistic th .40 | 119 | 0.764 | 0.663 | |
| depth-2 GBM @164/cyc | 164 | 0.63 | 0.64 | lead time not extendable (chain data arrives with the load) |
| depth-3 GBM @132/cyc | 132 | 0.58 | 0.58 | |
| recency boost (recently-routed experts) | | ~0.09 | | recent+nonresident = recently evicted = stale; negative |
Features that matter (GBM ablation @157/cyc): max-prob/sum-prob/rank/layer/recent each worth <1 pt; max-prob+position alone 0.60/0.68. Candidates in top-24 by max-prob cover 0.93 of needed nonresident (ceiling) vs 0.73-0.78 for router top-10 union.
SIM-vs-LIVE (R3 partial): offline prediction of the logistic scorer (th .35: issued 131, p 0.730, r 0.695) vs live (cap5: issued 140, p 0.741, r 0.669, 588 cycles): within 7%/1.5%/4%. 
Schedule simulator (sim.py, single-server SSD model) FAILED validation: it predicts 94-95% no-wait and ~100 MB/token versus live 86.5% / 213 MB/token. Cause: unmodelled live behaviour (reads for ~1/3 of demand bytes could not be attributed to needed experts: an5.py D_not_needed 35 of 108 GB; 38% of late predictions have no spec read in the lead window; 12% both a spec and a demand read). Not used for decisions; live ABAB is the arbiter.
Late-prediction anatomy (an4.py, cap4, layers 2-45): of class-2 (predicted, not ready) experts: 49% waited on an in-flight spec read (no demand read), 38% no spec read found in the lead window then demand read, 12% both. So lateness is mostly queueing/in-flight wait, duplication is minor (~12%).

## Live ABAB 1: logistic prefetch scorer (SPLASH_PREFETCH_SCORER=lr, evidence/abab1), sampled 1024 tok seed 42, 3 interleaved pairs, prod env
| arm | tg/s median (min-max) | steady footprint |
| base | 16.04 (15.43-16.08) | 14,475.5 MB |
| lr th .35 | 15.53 (15.32-15.58) | 14,475.2 MB |
| lr th .25 | 15.61 (15.31-15.86) | 14,475.2 MB |
-3.2% / -2.7%, inside base spread (0.65) => NOT a win, no keep. Live capture with scorer th .35 (cap5): precision 0.741 recall 0.669 issued 140/cyc (offline predicted .730/.695/131), unused spec 39.9 -> 25.6 MB/token, total MB/token 212.8 -> 208.0, no-wait hit 86.5% -> 86.5% (unchanged), tg/s unchanged. Conclusion: wasted bytes are not what limits the decode cycle; confirms spec 36 lever (c) (confidence dropping net negative) with a better confidence model.

## Eviction next-use predictors on router scores (evict2.py/evict3.py, cap4 data, 87 slots/layer uniform, held-out second half, kept-hit %)
lrup (LRU+batch protection) 75.45 | co-activation 76.48 | EWMA of router max-prob (near-miss) a=.05/.2/.5: 75.0/73.9/71.8 (WORSE) |
decayed-frequency of ACTUAL routes (EWMA of needed indicator) a=.30/.15/.10/.05/.03: 76.0/76.6/77.3/78.7/79.4 | +co 77.4 (no gain over freq alone).
=> kept-hit headroom is in slow-decay frequency (+4 pt at half-life ~23 layer-cycles), not in router-score predictors. The engine already runs LRFU (half-life 128 'epochs' per SlotRecycler); live test of longer half-lives in ABAB 2.

## ABAB 2 (LRFU half-life, evidence/abab2) and ABAB 3 (scorer with more recall, evidence/abab3)
| arm | tg/s median (min-max) | resident hit | no-wait hit | total MB/token |
| base (abab2) | 15.46 (15.33-15.57) | 0.805 | | 218.1 |
| LRFU half-life 400 | 15.20 (14.37-15.43) | 0.795 | | 226.0 |
| LRFU half-life 1200 | 15.69 (15.28-15.84) | 0.802 | | 219.9 |
| base (abab3) | 15.22 (15.09-15.53) | 0.805 | 0.861 | 219.7 |
| scorer th .15 | 15.35 (15.16-15.82) | 0.805 | 0.862 | 227.3 |
| scorer th .10 + limit 14 | 15.37 (15.35-15.47) | 0.808 | 0.866 | 233.9 |
(abab1: base 0.808/0.864/213.1; lr35 0.806/0.862/204.2; lr25 0.807/0.863/210.0.) Footprint unchanged (14,475 MB steady) in every arm; no memory change.
Reading: neither more precise (lr35), more complete (lr10 recall ~.85), nor differently-aged cache changes the live hit mix. Resident kept-hit stays 80-81%, no-wait 86%. The sim's +4 pt from slow-decay frequency does not transfer: live LRFU half-life 400/1200 is flat. Prediction accuracy is therefore NOT the binding constraint on the 95% target; the late-but-correct class (7.9%) is, and its lead time is bounded by when the router chain's data exists (one layer ahead).
Not done: greedy identity + sabotage (R5) -- nothing reached keep status; prefetch ordering cannot change outputs by construction (read timing only) but this was not measured. R6 deploy: none (no arm >= +5%). Nothing deployed, ~/.kaplumba/bin/stack untouched.
Open leads (not tested): (1) earlier prediction info than the chain (token-conditioned TokenExpertTable intersection, agy rank-2); (2) per-read priority by consume time inside the SSD queue; (3) spec 39 early submit (other agent) which attacks the same lateness.
