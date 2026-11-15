# 36 late-read-trace — add the 3 trace fields spec 35 needs, capture one run, re-score the late-prediction levers
Context: ideas-25tps/35 (KILL as scoped, parked): 43.3% of demand loads were correct-but-late predictions; last speculative
read overruns consume time in 76.7% of batches (p50 0.41 ms); EST stall upper bound ~10 ms/cycle. Levers unscoreable because
the SPLASH_SSD_TRACE ring (branch agent/ssd-fill, commit 7255791, runtime/model/SsdTrace.hpp) lacks fields.
## Requirements
R1 Add to the trace (env-gated, zero cost when off, fixed-size ring — no memory growth when on beyond the existing 8 MB):
   (1) prediction-available timestamp at load() entry per block, (2) per-read expert id + layer + consumed flag
   (was the speculatively read expert actually routed/used), (3) trace of the deferred in-flight wait (ExpertStore.cpp ~1916).
R2 Greedy identity trace-on vs trace-off (2 prompts x 256 tok) to prove no behavior change.
R3 One traced prod-config run, 1024 sampled tok, seed 42.
R4 Re-score with spec 35's script (~/.kaplumba/scratch/r35/lead.py, extended): (a) submit-earlier ceiling using real
   prediction-available times; (b) priority: if consumed speculative reads for the NEXT stage were served before
   unconsumed/later ones, how many ms/cycle of stall vanish (simulate reorder on the measured service times).
   Go (→ implementation spec) only if a lever shows >= 5 ms/cycle.
## Restrictions
Trace-only engine change (no scheduling change in this spec). One model process at a time. Own worktree.
## Acceptance
Committed trace commit hash, identity result, evidence/ with gap+lead outputs, go/kill with ms numbers.
