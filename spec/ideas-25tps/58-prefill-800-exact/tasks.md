# Tasks — spec/ideas-25tps/58

Gate for every product task (T1-T4): 4/4 md5 identity vs build-ref; sabotage of the new path makes identity fail;
ABAB ×3 vs previous accepted build (paste5k, paste8k, followup) with median paste5k TTFT faster beyond spread;
fp_peak not above; followup unchanged. Rejected tasks are recorded with numbers and reverted.

- [ ] T0 (BLOCKED 2026-11-16: Metal working-set budget dropped 24.1→19.1 GB; identity cannot load, see implementation_notes) Worktree wt-58 from e67ec88, build, freeze `build-ref/`; op-trace profile of paste5k (build-prof, not
  committed); refreshed time table in implementation_notes.md. Also record whether spec 57 T4 2-layer lookahead is
  actually active (server.log printed `depth=1`).
- [ ] T1 hc-down split-K / full-core tiling (R1). Files: dense prefill kernel + dispatch. Test: per-shape bitwise
  or ulp check vs old kernel in engine-tests, then gate.
- [ ] T2 Pre-GPU host time off the TTFT path (R2). Files: Runtime.cpp, ExpertStore.cpp. Test: timestamps of
  pre-GPU span before/after, then gate.
- [ ] T3 Gather fused into MoE gate_up (R3). Files: moe_gguf.metal, ops/MoE.*. Test: bitwise expert output vs
  old path on a captured layer, then gate.
- [ ] T4 Indexer score + router tiles (R4). Test: bitwise vs old, then gate.
- [ ] T5 ANE feasibility report (R5, research, separate agent, no model load). Output: evidence/t5/ + notes.
- [ ] T6 Final ABAB ×3 build-ref vs final; summary numbers.
