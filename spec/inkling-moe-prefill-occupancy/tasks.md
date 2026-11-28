# Tasks

- [ ] T1 — Audit served Splash MoE projection source and recommend one schedule-only candidate. Files: `runtime/metal/kernels/common/moe_gguf_expert_tile.h`, `runtime/metal/kernels/shared/moe_gguf.metal`, report under this spec. Test: source/build identity check only; no model load. Stop if exact reduction order cannot be preserved.
- [ ] T2 — Implement the single approved candidate in an isolated Splash worktree and add sabotage-backed exactness tests. Files: only the audited kernel and focused test files. Test: relevant kernel suite plus deliberate sabotage failure, then restored pass; no model load.
- [ ] T3 — Run source-matched direct A/B profile and inspect scratch/footprint. Files: this spec evidence and notes. Test: alternating baseline/candidate runs; reject if gain is within spread or memory rises.
- [ ] T4 — Coordinator runs interleaved production-sampler Studio A/B at matched prompt shapes, validates UI, measures `phys_footprint`, and either retains or reverts. Files: this spec evidence and performance spec notes. Test: exact Studio flow and existing acceptance benchmark.
