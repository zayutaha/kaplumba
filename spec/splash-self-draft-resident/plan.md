# plan
Worktree: new worktree from agent/stack (~/.kaplumba/dev/wt-stack) at ~/.kaplumba/dev/wt-selfdraft, own build dir.
Touchpoints (agent to confirm by reading): MoE layer dispatch (MoE.hpp), ExpertStore residency query
(ExpertStore.cpp slot table / claim), decode step loop (Engine.cpp / Scheduler.cpp), verify sampler for the exact
acceptance formula (dflash-sampling spec has it).
Phase 1 = probe only: extra forward per step, resident-only, logged, no side effects. Measure first, design phase 2
(real drafting loop, KV handling, read pre-issue) only if gates pass.
Risks: probe doubles GPU work per step (fine, measurement only); residency snapshot races with background loads
(take one snapshot per layer at dispatch); renormalization choice affects q (record it).
Mapping: R1→T2, R2→T3, R3→T5, R4→T5, R5→T4.
