# tasks — splash-moe-nonmma-decode (engine commits in ~/.kaplumba/dev/wt-moe-nm, branch agent/moe-nm)

- [ ] T0 worktree + baseline build/tests (gguf-moe-e512, moe-hybrid, execution-plans pass on 46b504f)
- [ ] T1 kernels: `common/moe_nm.h`, instantiations in linear_gguf_sgmatrix.metal (gate/up x4 routed fmts, down x2, dbg twins); test: metallib builds -Werror, PSO max threads >= 128
- [ ] T2 host: `MoeGgufTile::NonMma`, `MoeShape::nmFormats`, env `nm` (decode only), MoE.cpp dispatches, QwenTarget finish + log; test: builds, existing tests pass
- [ ] T3 gguf_moe_test: NonMma in tile loops (B1-B4 decode + 8-row-tile steps, verified rows) with supported formats; fp64 bounds + bitwise batch invariance
- [ ] T4 moe_nm_test: fp32-dump twins, identical-row / distinct-row / permutation cases, Round-4 gap analysis; sabotage proves test fails
- [ ] T5 execution_plans_test policy cases; workspace bytes (AC6); gguf-moe-benchmark nm column
- [ ] T6 Flash-Next nm vs register vs fp64 rel-L2 microtest (AC4)
- [ ] T7 validate-nm.sh + conversion docs + (optional) cherry-pick GPU_OP_TIMES diagnostics
