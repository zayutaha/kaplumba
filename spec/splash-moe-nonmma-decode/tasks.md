# tasks — splash-moe-nonmma-decode (engine commits in ~/.kaplumba/dev/wt-moe-nm, branch agent/moe-nm)

- [x] T0 worktree + baseline (gguf-moe-e512, moe-hybrid, execution-plans pass on 46b504f) -- no commit (branch point 46b504f)
- [x] T1 kernels: `common/moe_nm.h`, instantiations in linear_gguf_sgmatrix.metal (gate/up x4 routed fmts, down x2, dbg twins); test: metallib builds -Werror, PSO max threads >= 128 -- e3ccbff
- [x] T2 host: `MoeGgufTile::NonMma`, `MoeShape::nmFormats`, env `nm` (decode only), MoE.cpp dispatches, QwenTarget finish + log; test: builds, existing tests pass -- f56712a (+ workspace == staged: nm writes row sums into expertOutput)
- [x] T3 gguf_moe_test: NonMma in tile loops (B1-B4 decode + 8-row-tile steps, verified rows) with supported formats; fp64 bounds + bitwise batch invariance -- 4f17ce4
- [x] T4 moe_nm_test: fp32-dump twins, identical-row / distinct-row / permutation cases, Round-4 gap analysis; sabotage proves test fails -- see git log agent/moe-nm "T4"; sabotage recorded in notes
- [x] T5 execution_plans_test policy cases; workspace bytes (AC6); gguf-moe-benchmark nm column -- T5 + T5b benchmark commits
- [x] T6 AC4 covered by gguf_moe_test fp64 stats (nm 0.01-0.05% of outputs differ from bf16(fp64) vs register 0.08-0.34%); no separate microtest
- [x] T7 validate-nm.sh + bench/{nm_ab.py,make_selection.py} + GPU_OP_TIMES cherry-pick (UNTESTED against the model; `check` mode refuses while the download is incomplete)
- [x] T8 routed experts on nm, shared expert on the register MMA kernels (`moe_expert_gguf_sg_*_sh`), sums-skipping gather with 0 groupedSumsBytes (workspace == staged); fp32 batch invariance verified and sabotage proven to fail -- cf289ab, 19d4a05
- [x] AC7-AC9 on real model (validate-nm.sh after shard 1 defragmentation REPLACED OK): ident (code 512/512, repeat 287/287 identical; prose diverges at token 61, long at 195; max drift 4.98); ops (MoE ms 18.16 -> 17.56 ms/cycle, -3.3%); tps (off median 6.16 [6.15..6.17] vs on median 6.36 [6.32..6.39], +3.2%)
