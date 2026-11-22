# 76 Tasks — Context-Elastic Expert Arena

- [x] T01 Offline memory math & headroom validation: calculate exact per-token KV bytes and maximum safe elastic slots for $L \le 2,048$ within 10.70 GB. (Proven bounded: max +300 slots = 13.0 tok/s within 10.7 GB. +1200 slots needs 12.16 GB. Bounded -> Stage 2 is the primary lever.)
- [ ] T02 Implement elastic slot calculation and threshold scaling in `ExpertStore.cpp` gated by `SPLASH_CONTEXT_ELASTIC_ARENA`.
- [ ] T03 Implement gradual LRFU eviction path when context length crosses 2,048 toward 4,096 tokens.
- [ ] T04 Write unit test for elastic slot allocation and downscale eviction, with sabotage verification per AGENTS.md §3.4.
- [ ] T05 Build engine binary in worktree, verify Gate 1 invariance, and test greedy identity across `short`, `mid`, `chat4`, `paste5k`.
- [ ] T06 Measure live multi-turn decode speed via `gpujob.py` at $L \le 2,048$ tokens, verifying $\ge 21\text{ tok/s}$ and $\le 10.70\text{ GB}$ steady footprint.
