# 40 agy-offline-sims — parallel offline simulations feeding spec 38 (95% ready + kept toward 87.5%)
Three independent agy instances, OFFLINE ONLY (no model, no builds, no splash processes, no engine edits), each in its own
scratch dir, run with `nice -n 19` so live benchmarks on this box are not disturbed. Results go to their own out.md;
the coordinator verifies and forwards to the spec 38 agent.
Baseline sim: ~/.kaplumba/scratch/r37/sim37.rb (copy, never edit in place); traces ~/.kaplumba/scratch/deep-oracle/trace-b0/routes.jsonl
and ~/.kaplumba/scratch/bogus0/trace1k/routes.jsonl; 93 slots/layer; held-out = tune on first half, score second half.
Reference numbers: LRU 74.6, LRU+batch protection 76.7 (= live engine), Hawkeye+prot 77.2, Belady 87.5.
## S1 (dir ~/.kaplumba/scratch/r40-s1): prefill-topic prior + burst-end/hazard eviction, and their combination, on top of
   LRU+batch protection. Report held-out kept-hit % both traces + an inverted-version sanity check.
## S2 (dir ~/.kaplumba/scratch/r40-s2): co-activation partner graph next-use predictor (top-16 partners per (layer,expert),
   built causally online or from the tuning half), metadata <= 1 MB; same reporting.
## S3 (dir ~/.kaplumba/scratch/r40-s3): prefetch waste anatomy on the spec 36 trace
   (spec/ideas-25tps/36-late-read-trace/evidence/t3-trace.csv.gz, format in lead36.py.txt): which speculative reads are
   unused — by verify-row origin (row 0 vs draft rows) if inferable, by rank position under PREFETCH_LIMIT padding, by layer.
   Estimate bytes saved and hits lost for "row-0 only", "cap k per layer", "union without padding".
## Acceptance
Each out.md: method, exact commands, numbers, sanity check. No claims without a run.
## S4 (dir ~/.kaplumba/scratch/r40-s4): combine kept-hit predictors on the same harness as S2 (sim40_s2.rb, 93 slots, held-out):
   (i) decayed frequency of actual routes (EWMA of the "needed" indicator, sweep half-life incl. very slow; spec 38 agent saw
   79.4% at a=.03 on its own data), (ii) S2 co-activation, (iii) S1 hazard N=150, and combinations (score = weighted sum or
   lexicographic). Report held-out kept-hit both traces, the best combo's metadata size, inverted sanity check.
## S5 (dir ~/.kaplumba/scratch/r40-s5): cross-layer slot pooling. Same total slots (93x48=4464), but slots shared across
   layers (global LRFU/LRU+protection pool with a per-layer floor F, sweep F = 0, 20, 45, 70) vs per-layer fixed 93 and vs
   the shipped per-layer optimal table (spec engine-per-layer-slots plan.md). Held-out kept-hit both traces; inverted check.
   Also check what runtime/model/GlobalSlotPool.hpp in wt-stack already supports (read only).
## S6 (dir ~/.kaplumba/scratch/r40-s6): multi-turn prefill isolation. Find any routes log with >=2 turns (scratch/*/routes.jsonl,
   phase field prefill/decode). Simulate turn N+1: prefill accesses allowed to use only a small transient ring of R slots per
   layer (sweep R) vs today (prefill competes with decode slots). Report decode kept-hit in the first 64/256 tokens of turn
   N+1 and overall. If no multi-turn trace exists, synthesize by concatenating two single-turn traces (prompt2 prefill after
   reply1 decode) and say so.
