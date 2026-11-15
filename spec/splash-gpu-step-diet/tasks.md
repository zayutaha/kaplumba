# tasks — splash-gpu-step-diet
- [ ] T0 worktree ~/.kaplumba/dev/wt-gpu-diet (agent/gpu-diet from agent/stack f9a6381), builds clean; copy+retarget bench scripts.
- [ ] T1 instrumented baseline run: per-cycle buckets + dispatch counts; closure within 5% of wall.
- [ ] T2 write ranked bucket table with estimated ms saved per candidate.
- [ ] T3 no-model microbench for the top candidate (if kernel-side).
- [ ] T4 implement top candidate behind env flag (and second if time allows), one commit each.
- [ ] T5 greedy identity per flag, 2 prompts x 256 tok, + sabotage check.
- [ ] T6 ABAB >=3 pairs, medians + ranges, phys_footprint_peak.
- [ ] T7 keep (default-on in agent/stack, deploy ~/.kaplumba/bin/stack/splash with backup) or kill with numbers.
