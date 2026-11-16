# plan — 53
- Worktree ~/.kaplumba/dev/wt-topk (branch agent/topk from agent/gpufloor 7671542), frozen build-k.
- R1: moe.metal moe_route_select: params.top_k = k | k_eff << 16 (layout keeps 10 routes, ranks >= k_eff weigh 0);
  ops/MoE.cpp addRoutes sets k_eff for rows >= SPLASH_PREFILL_EXPERTS_MIN_ROWS (512). Quality-exact emulation of top-k_eff routing
  (0-weight routes add exactly 0), no speed change.
- R2: bench/quality.py (spec 52 harness + modellock), arms k=10 (env unset), 9, 8, 7, 6.
- R3 (only if R2 shows clean k): MoE plan with expertsPerToken = k_eff for long prefill (routes, grouping, combine strides), or drop
  0-weight routes in moe_group_routes; measure.
