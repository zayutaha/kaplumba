# Plan
- Base: agent/ttft eb38354 (deployed). Worktree ~/.kaplumba/dev/wt-ready95, own build dir, port 19001.
- Bench: spec 43 bench/mt.py (multi-turn, sampled, recommended settings; detects server death per 32358202).
- Ready/kept split per run: use the counters that spec 38 used (see its notes) — they must be printed per arm.
- R0, R1 run while spec 45 owns ExpertStore; R2-R4 after release; rebase on agent/carry if spec 45 keeps changes.
- GPU: one model process at a time (engine lock; exit 75 = busy -> do offline work, retry). Never wrap in lockf.
- Mapping R0→T0, R1→T1, R2→T2, R3→T3-T4, R4→T5, R5→T6.
