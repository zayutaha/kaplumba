# implementation notes — splash-moe-nonmma-decode
(append as work proceeds)

- 2026-11-09 setup: worktree `~/.kaplumba/dev/wt-moe-nm`, branch `agent/moe-nm` from 46b504f; own `build/` inside the worktree.
  Build: `make -j8 build/splash.metallib build/engine-tests/<test>`; full lib+3 tests from scratch took 27 s on this box.

## Result summary (2026-11-09, no model loaded anywhere in this spec so far)
Everything that does not need the model is done and green; the flag is default OFF. **The in-engine measurements do not support
turning it on as built**: with the shared expert on the nm tile, 1-lane decode is 0-23% SLOWER than staged (details below). The
prototype's -29% is reproduced only for a "prefill plan of 1-4 rows" (no shared-expert cost); see "Why the prototype number did
not transfer". Recommended next step is T8 (shared expert stays on the MMA register kernels), not shipping T1-T7 as is.

## Commits (engine branch agent/moe-nm in ~/.kaplumba/dev/wt-moe-nm)
T1 e3ccbff kernels | T2 f56712a host plumbing | T3 4f17ce4 gguf_moe_test | T4 moe-nm fp32 test | T5 policy tests | T5b benchmark |
plus cherry-picked SPLASH_GPU_OP_TIMES diagnostics (gpuopt T1-T3: 30504c0, 967ec3b, dd4fdc4; off by default).

## Real model formats (read from the GGUF header of the downloading shard, matches r14-verify-moe.md)
GGML ids: 18 IQ3_XXS, 20 IQ4_NL, 21 IQ3_S, 22 IQ2_S, 23 IQ4_XS, 42 Q2_0, 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K.
routed gate==up: IQ3_XXS 17 layers, IQ2_S 20, IQ3_S 10, IQ4_XS 1 | routed down: IQ4_NL 39, Q2_0 9 | shared gate: Q4_K 16, IQ4_XS 15,
Q6_K 13, Q5_K 4 | shared up: Q4_K 14, IQ4_XS 13, Q6_K 13, Q5_K 8 | shared down: Q8_0 48. Hidden 2560, intermediate 640, 512 experts,
top 10, one shared slice. The scratch prototype only instantiated IQ3_XXS/IQ2_S + shared Q8_0 and decoded any other segment as
Q8_0 (r14 verifier); the engine integration instead (a) has a kernel per routed format {IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS} (gate/up) and
{IQ4_NL, Q2_0} (down), (b) runs the shared tile through a switch over {Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0}, (c) any other id poisons the
output with NaN in the kernel and is refused on the host (`moeNmRefusal`, whole model, logged by QwenTarget::finish; MoE.cpp
`requireNm` throws on a plan built from unvouched weights). No silent fallback decode anywhere.
Linear formats decode to fp32 weights s*(code-Zero)+m with the scale folded in (no row-sum correction as the MMA path); Q2_0 and
Q6_K carry a zero point, Q4_K/Q5_K a min.

## Round-4 open gap (4/11 experts differ at 4 distinct rows): resolved
Cause: the tile builder (moe.metal moe_group_routes_phase) takes a token's slot in its expert's tile from an atomic cursor
(`atomic_fetch_add(&cursors[expert])`), so a token's tile row differs run to run and with companions; the R4 debug twin dumped tile
row 0, i.e. sometimes another token's sums. The kernel chain of a (row, column) does not depend on its row index or on NR.
Proof: `dev/tests/engine/moe_nm_test.mm` dumps the fp32 sums of every live row through the `_dbg` twins, maps them to (token,
expert) through routeRows/selected, and compares bit for bit across: token alone (verify rows 1), 8 identical copies, 7 and 31
distinct companions, token at rows 0/5/7/19/31, 4 repeats each; the token sat at all 8 tile rows; three real-model format tuples
(IQ3_S/Q2_0/Q4_K/Q5_K, IQ2_S/IQ4_NL/Q6_K/IQ4_XS, IQ3_XXS/IQ4_NL/IQ4_XS/Q6_K): 60 token runs each, 0 differences; twins == production bf16.
Sabotage (restored afterwards): `part = NR > 1 ? (c & 1) : (c >> 1)` in the fused gate/up -> "8 identical copies repeat 0 ...: fp32
gate sum of expert 0 column 0 differs: -1.30481863 vs -1.30481672 (tile rows 0 vs 3)"; same in the single-stream (down/shared) walk
-> "fp32 down sum of expert 0 column 3 differs: 146.980621 vs 146.980606 (tile rows 0 vs 1)". Sabotage of the Linear decode (drop
`- Zero`) -> gguf_moe_test: "gate/up of row 0 expert 16 column 0: 0.251953 outside [1.140441, 1.215141]" (expert 16 = shared slice).
Sabotage of the workspace (sums buffer kept for NonMma) -> execution_plans: "the non-MMA decode plan's workspace differs from the staged plan's".

## Memory
NonMma decode plan workspace == staged plan's, byte for byte (execution_plans_test): nm reads no row sums, so its gather/prepare
dispatches write them into `expertOutput` (16/3 times larger, untouched until the down dispatch) and `groupedSumsBytes` is 0.
NOTE: this alias is incompatible with T8 (shared tile on the MMA register kernel reads the sums while the nm down writes
expertOutput rows): T8 needs the sums buffer back (0.54 MB at 1 lane up to 2.2 MB at 4 lanes) or a sums-skipping gather.

## Test results
gguf_moe_test NonMma cases (GGUF_MOE_NM_ONLY=1, shader validation on), default 1024/512/16 shape and E512 (2560-class K=640 down,
512 experts, top 10): 8 model tuples x (decode B1-B4 + prefill 263/27/9/8, fp64 bounds, bitwise equal rows across widths and repeats),
permuted slot table, verified rows 8/5/2/1: all PASS. Error vs bf16(fp64): gate/up 0.01-0.05% of outputs differ (register path
0.08-0.34%, staged 7% on Q4_K), relative to sum|xw| at most 2.7e-3 (bf16 step level). Full pre-existing suites: see suite log
section below. Baseline (46b504f, unmodified): moe-hybrid, execution-plans, gguf-moe-e512 (9m50s) PASS.

## Performance in the engine (no model; random weights; Flash-Next shape 2560x640, 512 experts, top 10; `gguf-moe-benchmark`,
interleaved A/B, M4 Pro 20 cores, GPU ms per layer, medians of 20; lanes of 8 rows with GGUF_MOE_BENCH_VERIFY=n verified rows)
iq3xxs gate/up, iq4nl down, q80 shared. nm here = everything on the nm tile (as built):
| step | routing | staged | nm | delta |
|---|---|---|---|---|
| 1 lane, 1 verified row | random/pooled | 0.290 | 0.429 | +48% |
| 1 lane, 3 verified rows | random | 0.626 | 0.658 | +5% |
| 1 lane, 3 verified rows | pooled | 0.487 | 0.601 | +23% |
| 2 lanes x3 | random / pooled | 1.151 / 0.867 | 1.006 / 0.902 | -13% / +4% |
| 4 lanes x3 | random / pooled | 2.141 / 1.613 | 1.678 / 1.487 | -22% / -8% |
iq3s gate/up is the same within a few %. Prefill-plan reproduction of the prototype (1-4 live rows, no 8-row shared tile): -24% at 1 row.
Experiment (not shipped): nm for routed tiles only, shared tiles skipped (wrong output, timing only): 1 lane x3 rows -30% random /
-18% pooled; 4 lanes x3 -34% / -24%.
## Why the prototype number did not transfer
The shared expert is a tile of ALL the lane's rows (moe.metal: shared_tiles = rows / tile_rows over params.rows, not the verified
rows): 8 live rows per lane. The MMA tiles run 8 rows for the price of one; the nm kernel does 8 rows x 2 projections of
fma (ALU bound) and, past 4 rows, a second pass that decodes the weights again. That one tile costs more than the 10 routed 1-3 row
tiles save. The prototype benched 1-4 live rows incl. its shared tile, which real decode lanes never have. Also: putting the
shared-format switch inside the routed kernel cost another 0.13 ms/layer-dispatch (register pressure) -> T8 removes it.
## T8 proposal (not done)
Routed expert tiles on nm; shared tiles on the existing Register MMA kernels (they take Q4_K/Q5_K/Q6_K/IQ4_XS/Q8_0 at K=2560/640:
`quant_register_tensor`), through `_sh` variants that return on routed tiles; gate pass writes the shared gate into expertIntermediate
and the up pass reads it as aux and overwrites in place. Needs the groupedSums buffer back (see Memory). Tile choice is by expert KIND
(static), not by live-row count, so a token's result is still independent of companions/batch; this deviates from the letter of
"one kernel family for ALL decode tiles" (the staged/MMA shared tile is always the same full 8-row lane tile) and needs sign-off.
Expected: -18% to -30% of the MoE layer time on the iq3xxs bench at 1 lane / 3 rows (about 0.1-0.19 ms/layer, 5-9 ms/cycle).

## Commands
Build: `cd ~/.kaplumba/dev/wt-moe-nm && make -j8 build/splash build/splash.metallib build/engine-tests/{gguf-moe,gguf-moe-e512,moe-nm,execution-plans,gguf-moe-benchmark}`.
Tests: `GGUF_MOE_NM_ONLY=1 MTL_SHADER_VALIDATION=1 build/engine-tests/gguf-moe build/splash.metallib` (30 s); `...gguf-moe-e512` (4 min);
`MTL_SHADER_VALIDATION=1 build/engine-tests/moe-nm build/splash.metallib` (10 s); `build/engine-tests/execution-plans`.
Bench: `GGUF_MOE_BENCH_VERIFY=3 build/engine-tests/gguf-moe-benchmark build/splash.metallib flash-next 20 iq3xxs iq4nl q80`
(`GGUF_MOE_BENCH_PREFILL_ROWS=1` = 1-4 row prefill plans as the prototype benched).
Validation on the model: `~/.kaplumba/scratch/moe-gate/validate-nm.sh check|ident|ops|tps` (helpers in bench/). Model needs a Splash
selection dir (symlinks + model.json): bench/make_selection.py builds one from the new shards (clones the installed IQ3_S
selection's tokenizer/draft). The engine reads the GGUF directly; packed experts are optional (pack.c / expert_offsets.py usage in
the script header, not run). The old packed file ~/.kaplumba/models/splash-iq3-packed no longer exists.

## Existing suites on agent/moe-nm (shader validation on), all exit 0
moe-hybrid, moe-nm, gguf-moe-sigmoid, gguf-moe (default shape, all tiles/formats), gguf-moe-e512, moe-resident-trace off/on,
expert-store, moe-slot-map, moe-trace, execution-plans. (Whole `make test-engine` not run.)
