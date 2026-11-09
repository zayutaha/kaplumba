# spec/splash-moe-nonmma-decode — non-MMA routed-MoE decode kernels (SPLASH_MOE_TILE=nm)

Engine tree: `~/.kaplumba/dev/wt-moe-nm` (branch `agent/moe-nm`, from `wt-packed` HEAD 46b504f). Prototype and numbers:
`~/.kaplumba/scratch/moe-gate/results.md` Rounds 1-4, kernels `kernels/moe_gate_up_nm.metal`, `kernels/moe_down_nm.metal`
(tiling c1k2), bench `src/gate_up_r4.mm`.

## Goal
Cut decode GPU milliseconds in the routed-MoE expert passes (gate/up and down) of Qwen3.8-Flash-Next (2560 -> 640, 512 experts,
top 10, one shared expert) by replacing the staged / MMA expert tiles with register (fp32 FMA, no simdgroup_matrix) kernels
that decode each weight once and dot it against the 1-4 live rows of a tile. Standalone prototype: -29% layer time at 1 row,
-16% at 3 pooled rows, -26% at 3-4 random-routed rows (about 6.5-15 ms per decode cycle of 42 ms expert time). Integrate behind
`SPLASH_MOE_TILE=nm`, default OFF; staged stays the default. Validate on the real model when it is on disk.

## Non-goals / restrictions
1. Exact output, rounding level only: the nm kernels are not bit-equal to the MMA tiles (different add order in a group). Required
   when the model is available: greedy token identity vs the flag-off run on the standard prompts and logit drift <= 0.11
   (SPLASH_DUMP_TOPK top-5, the waiver threshold in `spec/splash-sampled-tgs/evidence/col-drift.md`).
2. No memory increase. Decode MoE scratch must not grow; any delta is measured, reported, and requires user sign-off
   (see plan.md, "Memory": the Table16 sums buffer is the one candidate).
3. ONE kernel family for ALL decode MoE tiles (gate/up and down, routed and shared expert tiles): never choose staged vs nm per
   tile by live-row count. A token's per-(route, column) result must not depend on its tile row, on the tile's other rows, or on
   how many rows the step has (batch invariance). The staged tiles round differently from nm, so mixing them breaks it.
4. Prefill path unchanged: prefill plans never select nm (SPLASH_MOE_TILE=nm affects decode plans only).
5. Whole-model fallback: if any routed or shared expert format of any layer is outside the nm-supported set (or gate/up routed
   formats differ, sharedSlices != 1, K not a whole number of 64-input spans / meta units), nm is NOT used for any layer and a
   one-line stderr log says why. Never per tile, never per layer.
6. No Python in product code; no model loaded in this spec's pre-model phase (the model is downloading).
7. No change to the staged/register/hybrid code paths' behaviour or dispatch lists when the flag is unset or not `nm`.

## Requirements
R1. `SPLASH_MOE_TILE=nm` selects a new `MoeGgufTile::NonMma` for decode MoE plans when all blocks' formats are supported
    (`MoeShape::nmFormats`), else logs and keeps the default selection for the whole model.
R2. Supported formats: routed gate/up in {IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS} (gate format == up format per block); routed down in
    {IQ4_NL, Q2_0}; shared gate/up in {Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0} (gate and up may differ); shared down Q8_0. This is the
    exact set in `Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S` (checked from the GGUF header, see implementation_notes.md).
R3. Gate/up: one fused dispatch (gate and up of a column in one lane), SiLU(gate)*up epilogue with the same bf16 rounding as
    EpUpWithGate; down: one dispatch after the existing `moe_prepare_table16`. Same tile descriptors, indirect grids, slot table.
R4. Per-(token, column) result is independent of tile row position and of companions (proved at fp32 level, see AC3).
R5. Decode-plan workspace bytes: reported against staged (AC6).
R6. Existing test suite passes; new tests per AC.
R7. `~/.kaplumba/scratch/moe-gate/validate-nm.sh` runs the model-dependent acceptance (AC7-AC9) when the model arrives, and the
    conversion steps the engine needs for the GGUF are documented (implementation_notes.md).

## Acceptance criteria
AC1. Round-4 open gap closed: the "4/11 experts differ at 4 rows" finding is explained (tile builder places a token in a
     run-dependent row; the old test dumped tile row 0) and the kernel result is shown independent of tile row.
AC2. fp32-dump twins (`*_dbg`) record every live row's fp32 gate/up (and down) sums; test compares per (token, expert) bitwise across
     batch sizes, companions (identical copies and distinct rows) and row permutations: 0 differences. A sabotage
     (a chunk-grouping or row-dependent chain) makes it fail with a diagnosable message; failure mode recorded.
AC3. gguf_moe_test (E512 Flash-Next-shaped, K=640 down) with the NonMma tile: gate/up, down and combined outputs inside the fp64
     projection bounds for every supported format combination; rows bitwise equal across B1-B4 decode and 8-row-tile prefill-sized
     steps (same tile kind); repeat-run bitwise.
AC4. nm vs register path vs fp64 at Flash-Next shapes (2560/640/512/top-10): rel-L2 vs fp64 not worse than register's.
AC5. execution_plans_test: policy tests (env nm picks NonMma for decode only; unsupported-format shape falls back whole-model with
     log; prefill unchanged).
AC6. Workspace bytes of NonMma decode plan vs staged: printed; extra bytes <= Table16 sums only; user told the number.
AC7. (model) greedy token identity flag off vs on on the 4 standard prompts; logit drift <= 0.11.
AC8. (model) interleaved A/B tok/s at sampled settings (temp 0.7, top_p 0.8, top_k 20, presence 1.5), medians + spread.
AC9. (model) SPLASH_GPU_OP_TIMES decode-only MoE ms off vs on.

## Open questions
- Real-model per-cycle gain (needs model; prototype range 6.5-15 ms of 42 ms expert GPU time).
- Whether the sums-buffer growth (AC6) is acceptable or must be removed with a sums-free gather variant (decided on the number).
