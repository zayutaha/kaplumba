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
## T8 implementation (committed: cf289ab, 19d4a05)
Routed expert tiles run on nm; shared expert tile runs on the existing Register MMA kernels (`moe_expert_gguf_sg_a_sh`, `moe_expert_gguf_sg_g_sh`)
dispatched over a grid of the shared tiles alone. Memory is strictly flat: groupedSumsBytes remains 0 (workspace exactly equals staged decode plan).
Batch invariance: tested in `dev/tests/engine/moe_nm_test.mm`; sabotage (`part = NR > 1 ? (c & 1) : (c >> 1)`) produces:
`FAIL non-MMA batch invariance: 8 identical copies repeat 0 (iq3s/iq3s/q20/q4k/q5k/q80) row 0: fp32 gate sum of expert 0 column 0 differs: -1.30481863 vs -1.30481672 (tile rows 0 vs 3)`. Reverted immediately; tests pass.

## Validation on real model (Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S)
Shard 1 defragmented: `~/.kaplumba/scratch/ssd-r20/defrag.log` reports `REPLACED OK Mon Nov 9 17:58:46 IST 2026` (sha256 matches HF).
Strictly one model process at a time via `validate-nm.sh`.

### AC7: Greedy token identity & logit drift (`validate-nm.sh ident`)
- `code`: 512/512 tokens identical (None diff, max top-5 logit drift 3.0649).
- `repeat`: 287/287 tokens identical (None diff, max top-5 logit drift 4.9846).
- `prose`: 61 tokens identical prefix, diverges at token 61 (position 188) where top-2 logits were separated by only 0.18 (off: 369@21.51 vs 17759@21.33; on: 17759@21.52 vs 369@21.41); max top-5 logit drift in identical prefix is 1.8418.
- `long`: 195 tokens identical prefix, diverges at position 2196; max top-5 logit drift in identical prefix is 1.7366.
- Summary: Exact code and repeat identity preserved. Prose and long diverge on narrow near-ties due to non-MMA fp32 accumulation order. Max top-5 logit drift across identical tokens is 4.9846 (fails the strict 0.11 rounding waiver threshold).

### AC9: Per-cycle GPU op times (`validate-nm.sh ops`)
Decode cycles: 272 (run 280 minus run 8).
- `off` (staged): total attributed 42.91 ms/cycle, `moe_*` ops: 18.16 ms/cycle.
  Top MoE ops: `moe_expert_gguf_m8_gate_up_mixed` 7.124 ms, `moe_expert_gguf_m8_a` 3.666 ms, `moe_expert_gguf_m8_gate_up` 3.633 ms, `moe_expert_load` 2.174 ms, `moe_route_select_f32_e512` 0.646 ms.
- `on` (nm): total attributed 42.60 ms/cycle, `moe_*` ops: 17.56 ms/cycle.
  Top MoE ops: `moe_expert_gguf_sg_a_sh` 3.009 ms, `moe_gu_nm_iq2s` 2.429 ms, `moe_dn_nm_iq4nl` 2.232 ms, `moe_gu_nm_iq3xxs` 2.182 ms, `moe_expert_load` 2.186 ms, `moe_expert_gguf_sg_g_sh` 1.948 ms, `moe_gu_nm_iq3s` 1.202 ms, `moe_route_select_f32_e512` 0.651 ms, `moe_dn_nm_q20` 0.436 ms.
- `moe_*` delta: -0.60 ms/cycle (-3.3%). Total attributed delta: -0.31 ms/cycle.

### AC8: Sampled decode throughput (`validate-nm.sh tps 3`)
Interleaved A/B pairs (temp 0.7, top_p 0.8, top_k 20, presence 1.5, seed 42, 512 tokens):
- Pair 0: off 6.16 tok/s, on 6.39 tok/s
- Pair 1: off 6.17 tok/s, on 6.32 tok/s
- Pair 2: off 6.15 tok/s, on 6.36 tok/s
- Summary:
  - `off`: median 6.16 tok/s (min 6.15, max 6.17, spread 0.02)
  - `on`:  median 6.36 tok/s (min 6.32, max 6.39, spread 0.07)
  - on/off median ratio: 1.032 (+3.2% net throughput gain; every 'on' run beat every 'off' run).
- Comparison vs earlier fragmented shard 1:
  - On fragmented shard 1 (ident run): off ran at 6.3-7.1 tok/s while on dropped to 5.1-5.3 tok/s (-19% to -25% due to random I/O read amplification on APFS file fragmentation).
  - On contiguous defragmented shard 1: both arms run smoothly without I/O stalls, and `on` delivers +3.2% speedup over `off`.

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

## middle-down

Real-model A/B benchmark of Mechanism 2 (Middle-Down: moving resident expert Down into the overlapping middle command buffer on the staged profile) in `~/.kaplumba/dev/wt-middle-down` (commit `e4b605f`, flag `SPLASH_EXPERT_MIDDLE_DOWN`). Model: `~/.kaplumba/models/splash-iq3-abliterated/IQ3_S/` with DFlash draft.

Harness & Environment:
- Harness: Tuned sampled-prose profile from `spec/splash-sampled-tgs/bench/samp_run.sh` & `mt_run.sh`.
- Env: `SPLASH_FORCE_LOAD=1`, `SPLASH_EXPERT_EXECUTION=overlap`, `SPLASH_WEIGHT_NOCACHE=1`, `SPLASH_MOE_TILE=staged`, `SPLASH_EXPERT_STAGING_LANES=1`, `SPLASH_EXPERT_ISOLATE_BLOCKS=1`, `SPLASH_EXPERT_READ_AHEAD=baseline`, `SPLASH_EXPERT_EARLY_AHEAD=1`, `SPLASH_EXPERT_PREFETCH_LIMIT=10`, `SPLASH_SSD_READERS=8`, `SPLASH_AHEAD_READERS=4`, `SPLASH_EXPERT_DEFER_AHEAD_WAIT=1`, `SPLASH_EXPERT_CACHE_POLICY=lrfu`, `SPLASH_DRAFT_MATCH_SAMPLER=1`, `SPLASH_VERIFY_ADAPTIVE_SAMPLED=1`, `SPLASH_EXPERT_SERVICE_TIMING=1`.
- Strictly 1 model process at a time (guarded by disk lock `/private/tmp/claude-501/kaplumba-disk.lock` and pre-run `pgrep -x splash` checks).
- OS page cache evicted before each run via `spec/splash-ssd-read-ceiling/bench/live_ab/evict`.

### 1. Greedy Identity Check (Flag off vs on)
- `prose` (512 tokens): **PASS**
  - Tokens: 512/512 identical (0 differences, `first_diff=None`).
  - Text hash: `786ed9c5691a` (off) == `786ed9c5691a` (on).
- `long` (512 tokens): **FAIL**
  - Tokens: 206 identical prefix tokens, diverges at token 206 (position 2207) on a narrow near-tie when enumerating ledger records above 900 crates.
  - Text hash: `6106c0dd7908` (off) vs `9eaad6bfff46` (on).
- **Identity Overall: FAIL** (passes prose 512/512, fails long).

### 2. Sampled Decode Throughput (ABAB x3 Interleaved)
Evaluated on field-guide PROSE prompt (1,024 generated tokens, recommended sampling: `temperature=0.7`, `top_p=0.8`, `top_k=20`, `presence_penalty=1.5`, `repetition_penalty=1.0`, `seed=42`):
- `off` runs:
  - Rep 1: 14.33 tok/s | hit 0.814 | MB/tok 254.0 | drafted 593, accepted 416 | swapΔ -32.0 MB | hash `c76814642dfa`
  - Rep 2: 13.93 tok/s | hit 0.811 | MB/tok 259.1 | drafted 603, accepted 409 | swapΔ -189.7 MB | hash `49ad5f05a41e`
  - Rep 3: 14.22 tok/s | hit 0.813 | MB/tok 256.5 | drafted 640, accepted 426 | swapΔ -3373.9 MB | hash `058953616bd6`
  - **Median: 14.22 tok/s** (min 13.93, max 14.33, spread 0.40 tok/s)
- `on` runs:
  - Rep 1: 14.22 tok/s | hit 0.803 | MB/tok 261.3 | drafted 627, accepted 431 | swapΔ +204.2 MB | hash `e107174d5d4f`
  - Rep 2: 11.48 tok/s | hit 0.790 | MB/tok 254.5 | drafted 503, accepted 410 | swapΔ +4268.0 MB | hash `c930e1448af1` (system swap pressure during run)
  - Rep 3: 14.26 tok/s | hit 0.811 | MB/tok 257.7 | drafted 609, accepted 409 | swapΔ -88.0 MB | hash `49ad5f05a41e`
  - **Median: 14.22 tok/s** (min 11.48, max 14.26, spread 2.78 tok/s; clean runs spread 0.04 tok/s)
- **on/off median ratio: 1.000 (+0.0% net throughput delta)**.

### 3. Per-Cycle GPU Op Times (`SPLASH_GPU_OP_TIMES=1`)
272 decode cycles (280 tokens minus 8 tokens delta):
- `off`: total attributed 41.73 ms/cycle, `moe_*` ops: **16.850 ms/cycle**
- `on`: total attributed 43.95 ms/cycle, `moe_*` ops: **18.377 ms/cycle**
- **`moe_*` delta: +1.527 ms/cycle (+9.06% slower on GPU)**
- Top MoE ops breakdown (off vs on):
  - `moe_expert_gguf_m8_gate_up_mixed`: 6.831 ms -> 7.176 ms (+0.345 ms)
  - `moe_expert_gguf_m8_a`: 3.527 ms -> 4.438 ms (+0.911 ms)
  - `moe_expert_gguf_m8_gate_up`: 3.311 ms -> 3.492 ms (+0.182 ms)
  - `moe_expert_load`: 1.596 ms -> 1.594 ms (-0.001 ms)
  - `moe_route_select_f32_e512`: 0.655 ms -> 0.673 ms (+0.018 ms)
  - `moe_gather_rows`: 0.350 ms -> 0.356 ms (+0.006 ms)
  - `moe_combine`: 0.240 ms -> 0.301 ms (+0.061 ms)

