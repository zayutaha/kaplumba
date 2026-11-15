# implementation notes — 36

## 2026-11-15 implementer
- Engine worktree ~/.kaplumba/dev/wt-latetrace (repo git dir ~/.kaplumba/dev/splash-exact/.git), branch agent/latetrace from agent/ssd-fill 7255791. Build: `make -j8` (~30 s).
- T1 afccb88: CSV now kind,cls,block,bytes,t0,t1,expert,aux. New: R rows carry group expert/count; `P,L` (load(b) entry t0, mutex acquired t1), `P,T` (stage(b) entry), `C,Y/N` (ahead group consumed / not, at countAhead), `W,F` (deferred in-flight wait, t0..t1, expert, count).
- T1b 6c43173 (coordinator addition: confidence): `Q` row per planned speculative group right after its `B,S` row: t0=rank in the first ranking that named the expert (UINT32_MAX = unscored, e.g. token-table seed), t1=score*1000 where score = sum over rows of (router weight + 100) (occurrences = floor(score/100), mean weight = (score-100*occ)/occ). Free: predictionSum already computed in rankedExperts; trace-only arrays traceScore/traceRank (2 x experts, allocated only when SPLASH_SSD_TRACE set). First ranking wins, so depth-1 score is kept over depth>=2. Source of idea: agy r42 turn4 #1/#2/#5.
- Harness: bench/ssd_run.py = ssd-fill copy retargeted to wt-latetrace and PORT 18961 (stack_ab default 18947 is the memsplit agent's; sharing it would let wait_ready see THEIR server while we queue on the lock). bench/ident.py imports it.
- Gotcha: rebuilding the binary while a queued harness run is waiting on the lock swaps the binary under the arms; I killed and restarted the identity run after the T1b build so both arms use the final binary.
- Analysis script: ~/.kaplumba/scratch/r36/lead36.py (copy in evidence/lead36.py.txt).

## Results (trace commits afccb88 + 6c43173 on agent/latetrace; traced run evidence/t3-run, trace evidence/t3-trace.csv.gz)
- T2 identity: trace off vs SPLASH_SSD_TRACE on, greedy, prose+long x 256 tok, same final binary: token lists identical (evidence/t2-ident.log, PASS). Sabotage (flip token 128 of the traced list, REANALYZE=1 SABOTAGE=1) -> both FAIL first_diff=128 (evidence/t2-sabotage.txt). Two earlier ident attempts were discarded: a relative-path pkill did not kill the old ident, and both runs shared port 18961 so the queued run talked to the other's server. Final run was alone.
- T3: arm c, 1024 sampled tok, seed 42: 15.3 tg/s (untraced base 15.4-15.8), 597 decode cycles, window 66.9 s.
- Measured now (not bounded): demand W,D wait 34.6 ms/cycle; DEFERRED in-flight wait W,F = 9.76 ms/cycle (36.8 waits/cycle, p50 0.235 ms). That is the true host stall from late speculative reads (spec 35's 14.7 upper bound was 50% too high).
- Prediction available at load(b) entry; route(b) host time before stage(b) is only 0.013 ms. Entry -> B,S(b+1) = 0.51 ms mean; ~all of it is stage(b) = B,D submit + the W,F deferred waits (the early.want block sits AFTER the deferred loop, ExpertStore.cpp ~1900-1925 in 7255791).
- Consumed share of spec groups 64.1%. 30.7% of consumed spec reads finish after the consume time (overrun p50 0.25 ms).
- Lever (a) submit at prediction-available (= start the next block's spec batch before the deferred wait): CEILING 8.22 ms/cycle = sum min(delta, W,F of consuming stage). Ceiling only: device is saturated inside waits (4.26 GB/s) and demand has priority, so earlier-submitted spec reads may just queue; realistic share unknown.
- Lever (b) consumed-first reorder inside a batch (oracle, slot model): 1.72 ms/cycle. Ordering by real confidence (no oracle): -1.01 (worse).
- Lever (c) drop spec reads below confidence T (router weight mean over rows naming the expert; p10/p50/p90 = 0.052/0.078/0.142): stall saved vs extra demand time for consumed groups dropped (@4.26 GB/s): T=0.05 +0.65 vs 1.11 (net -0.46); T=0.10 +7.75 vs 19.8 (net -12.0); higher worse. Confidence does not separate consumed from unconsumed enough. KILL.
- Model caveat for (b)/(c): slot model keeps measured start slots and service times, ignores device contention changes; the (c) extra-demand cost is bytes/ceiling, not a re-simulation.
- Analysis script: evidence/lead36.py.txt; output evidence/lead36-t3.out (~5 min to run, O(n^2) section D).

## VERDICT: GO (conditional) for one cheap implementation spec; KILL (b) and (c).
Single lever clears 5 ms/cycle only as a ceiling: (a) 8.2 ms/cycle (<= ~7% of the 110 ms cycle, ~+0.9 tg/s if fully realised). Proposed follow-up: move the early.want spec submit ahead of the deferred in-flight wait loop and A/B it (ABAB, 3+ reps); expect well under the ceiling.
