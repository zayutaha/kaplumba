# tasks: spec/splash-token-prefetch-table
- [x] T1 offline replay gate on different texts (bench/*.py, evidence/replay-gate.txt). Result: GO (recall .33-.35, precision .78-.80 over L0-2 on prose families).
- [ ] T2 TokenExpertTable.hpp + unit test (learn/predict/threshold/eviction/halving, sabotage) + parity vs Python replay.
- [ ] T3 plumbing: MoeBuffers.inputTokens, PartTiles carries selected+tokens, flags parsed; flag off == unchanged (existing tests pass).
- [ ] T4 online learning at load round 0 + counters; flag on prints precision/recall in stats, no prefetch yet.
- [ ] T5 use for blocks 1..K-1 (table first, router prediction after).
- [ ] T6 block 0 cycle-start host step replacing recentRouted rule.
- [ ] T7 real model: greedy identity on/off (2 prompts); sampled prose ABAB x3.
- [ ] T8 footprint on/off; notes; tried-ledger entry; verdict.
