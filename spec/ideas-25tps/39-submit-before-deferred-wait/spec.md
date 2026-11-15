# 39 submit-before-deferred-wait — issue next block's speculative reads before waiting on in-flight ones
Source: ideas-25tps/36 (bcf92c99; trace branch agent/latetrace afccb88/6c43173). Measured: deferred wait for in-flight
speculative reads 9.76 ms/cycle; demand wait 34.6 ms/cycle; prediction-available → spec submit 0.51 ms, of which only
0.013 ms is route host work — the next block's speculative submit sits AFTER the deferred wait loop in stage(b)
(ExpertStore.cpp ~1903-1916 in wt-stack). Ceiling for submitting earlier: 8.22 ms/cycle (upper bound; device saturated).
## Goal
Move the next block's speculative submit ahead of the deferred wait loop; measure live. Metric tg/s.
## Restrictions
Exact (scheduling only). No memory increase. Behind env flag SPLASH_EARLY_SPEC_SUBMIT=1, default off until kept.
## Requirements
R1 Implement in worktree ~/.kaplumba/dev/wt-earlysub (branch agent/earlysub from agent/stack; cherry-pick agent/latetrace
   trace commits so the effect can be traced). R2 Traced run flag on: deferred wait ms/cycle and lead times vs spec 36.
R3 Greedy identity 2 prompts x 256 + sabotage. R4 ABAB ≥3 pairs (prefer 4) 1024 sampled tok seed 42, prod launcher env
   (see spec 34 bench: SLOTS_BY_LAYER=optimal etc.): tg/s medians+ranges, footprint bytes.
## Acceptance
Keep if median ≥ +3% with non-overlapping ranges (small cheap change; user wants every win) — then default-on in agent/stack,
deploy ~/.kaplumba/bin/stack/splash (backup). Else kill with numbers.
