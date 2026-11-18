# Plan
- T1 (agy, wt-68 from agent/draft-dump): rebuild, collect ~5-10k tokens via gpujob (shipping preset), verify the dump
  (sizes, continuity, top-k sums).
- T2 (agy, same worktree, offline Python in the worktree's out/ or tools/, not engine): R2 anatomy, R3 bounds, R4 cost
  model, R5 verdict.
- If GO: a new spec amendment for architecture, training and the engine integration (Metal kernels for the
  proofreader, memory proof).
Risks:
- The target top-k only exists along the committed path. Off-path acceptance must be bounded (state the assumption).
- Wider verify costs reads (spec 30).
