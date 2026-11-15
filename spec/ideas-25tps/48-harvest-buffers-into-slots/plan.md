# Plan
- Base agent/ttft eb38354 (deployed). Worktree ~/.kaplumba/dev/wt-harvest, own build dir, port 19021.
- R0 first, no code: inventory + per-item verdict; stop and report if nothing is truly idle.
- Slot reinvestment: ExpertStore capacity planning (plan.arenaBytes, optimal table ExpertStore.cpp ~366) — add slots per
  layer proportional to the optimal table; keep isolateBlocks.
- One model process at a time (no engine lock exists on this stack; check `pgrep -f serve-native` before starting; never
  start if another is running; never wrap in lockf). Harness must detect server death.
- Mapping R0→T0, R1→T1-T2, R2→T3, R3→T4.
