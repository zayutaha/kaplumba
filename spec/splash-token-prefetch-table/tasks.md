# tasks: spec/splash-token-prefetch-table
- [x] T1 offline replay gate on different texts (bench/*.py, evidence/replay-gate.txt). Result: GO. With the final C++-twin table (1024 entries/layer): L0-2 recall .30-.33, precision .78-.81 on chat/explanation/coding families; run1 single-session .28/.78.
- [x] T2 TokenExpertTable.hpp + unit test + C++/Python parity (3 scripts, 107k predictions incl. 46k evictions, identical). Commit 47ab0f0  (wt-token-table). Sabotage seen failing: threshold >= -> > (13 failures), evict-newest (13), no-halving (12), wrong pair replacement (12).
- [x] T3-T6 done together in one commit 26ed7da (wt-token-table) because they share the load/seed code; pieces below.
- [x] T3 plumbing: MoeBuffers.inputTokens, PartTiles carries selected+tokens, flags parsed; flag off == unchanged (existing tests pass).
- [x] T4 online learning at load round 0 + counters; flag on prints precision/recall in stats, no prefetch yet.
- [x] T5 use for blocks 1..K-1 (table first, router prediction after).
- [x] T6 block 0 cycle-start host step replacing recentRouted rule.
- [x] T7 real model: greedy identity on/off (2 prompts); sampled prose ABAB x3.
- [x] T8 footprint on/off; notes; tried-ledger entry; verdict.

Result: identity PASS (prose, code, repeat 512/512, 512/512, 287/287); sampled ABAB x3 off 13.96 (13.87-14.38) vs on 14.36 (14.15-14.41) = +2.9% median, inside the off spread (0.51). Verdict: small/noise-level positive, default stays OFF; see implementation_notes.
