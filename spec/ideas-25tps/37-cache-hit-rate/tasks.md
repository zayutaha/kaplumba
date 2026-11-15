## Phase A (Haiku)
- [x] A1 reproduce baselines on 2 traces — done; LRU 74.99/74.60, Belady 87.64/87.54 (trace-b0/trace1k) reproduce sim17. Evidence: evidence/a1-baseline-*.tsv. Commit: c9cadecf.
- [x] A2 policies a-d, held-out — done (a) Hawkeye, (b) W-TinyLFU, (c) reuse EWMA, (d) current-batch protection (lookahead variant skipped: no future-cycle routes in trace). Sabotage done. Evidence: evidence/a2-*.tsv. Commit: c9cadecf.
- [x] A3 pick + gate — winner Hawkeye+batch protection (held-out +2.53 trace-b0, +2.49 trace1k): GATE FAIL by 0.01 pt on trace1k. Verdict: KILL as scoped; Phase B not started (user may waive). Commit: c9cadecf.
## Phase B (Sonnet, if A3 passes)
- [~] B1 (not started: killed, see notes) worktree + policy (NOT STARTED — gate failed)
- [ ] B2 unit test vs sim + sabotage (NOT STARTED)
- [ ] B3 greedy identity (NOT STARTED)
- [ ] B4 ABAB + footprint (NOT STARTED)
- [ ] B5 keep/deploy or kill (NOT STARTED)
