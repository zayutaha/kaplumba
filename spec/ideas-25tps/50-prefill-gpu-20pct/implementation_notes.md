# implementation notes — spec/ideas-25tps/50

## Coordinator facts (2026-11-16)
- Baseline op times: evidence/optimes-t3-em2048x3.txt (spec 49 evidence/t3). Param counts: bench/ggufls.py
  `python3 -I bench/ggufls.py <shard1.gguf>`; shard 1 at
  `~/Library/Application Support/Splash/models/.resolved/7dd3f727…/target/…-00001-of-00002.gguf`.
- Expert shape: hidden 2560, expert intermediate 640, 512 experts, 10/token, 48 layers; expert ≈ 2.05 MB IQ3_S.
- ANE FFN split (runtime/ops/AneFfn.hpp) is W8A8 requantization → forbidden. Killed.
- Pre-repacked expert file on SSD → killed (21 GB free disk; plane layout +18% bytes; decode reads same file).
- Existing tools: dev/benchmarks/gguf_projection_benchmark.mm, gguf_moe_benchmark.mm, dev/tools/kernel_identity.py.
- Prefill tile constants: runtime/metal/abi/Gguf.h:13-30 (64 cols, 32 rows/simdgroup, 4 simdgroups, step 64).

## Implementer session 2026-11-16 (agent prefill-gpu)

### Setup
- Worktree `~/.kaplumba/dev/wt-prefill-gpu` (branch agent/prefill-gpu from ec06375), own `build/`. Scratch worktree for MoE
  prototypes (NOT part of the branch, files owned by spec 49): `~/.kaplumba/dev/wt-prefill-gpu-moe` (agent/prefill-gpu-moe-proto).
- Build: `make -j8 build/engine-tests/gguf-projection-benchmark build/engine-tests/gguf-moe-benchmark build/splash.metallib`
  (~30 s warm). Filter make output with `grep "error:"` (it prints every -Werror command line otherwise).
- Frozen base for A/B: base metallib + base benchmark binary copied to /tmp/claude-501/base/{base.metallib,bench-base,moebench-base}
  (ephemeral; rebuild from ec06375 + engine commit T0a if /tmp is cleared).
- Timing guard: scratchpad `quiet.sh` waits until `pgrep -f '[s]plash serve-native'` is empty, runs, and re-checks afterwards
  (discarding the run if one appeared). Spec 49's agent holds serve-native for long stretches (base paste run = 10+ min), so quiet
  windows are rare; correctness (bitwise) checks ran regardless, in bursts < 30 s except MoE M64 shader compile (~60 s CPU, GPU idle).
- zsh gotcha: `set -- $spec` does not word-split in zsh; scripts use #!/bin/bash.

### T0 results (quiet windows only)
- Practical matrix peak (dev/benchmarks/sg_peak_benchmark.mm, build/engine-tests/sg-peak-benchmark, median of 5, quiet):
  simdgroup_matrix half x half -> float register loop **7.78 TFLOPS**; MPP matmul2d 32x64x64 from threadgroup memory **7.69 TFLOPS**
  (spread < 1%). Under serve-native contention the same kernels read 6.8-7.3.
- Dense prefill kernel (`gguf_prefill_*_a/_r`, 128x64 tile) DRAM-cold weights, rows 2048 / 696, ms and TFLOPS at the real shapes:

| shape (N x K) | fmt | R2048 ms | TFLOPS | R696 ms | TFLOPS |
|---|---|---|---|---|---|
| 2560 x 6144 (ssm_out/attn_output) | q80 | 9.062 | 7.11 | 3.477 | 6.30 |
| 2560 x 640 residual (shexp down) | q80 | 0.995 | 6.74 | 0.385 | 5.9 |
| 10240 x 2560 | q6k | 15.21 | 7.06 | 5.468 | 6.5 |
| 6144 x 2560 | q6k | 9.172 | 7.03 | 3.377 | 6.5 |
| 10240 x 2560 | q5k | 15.30 | 7.02 | 5.515 | 6.5 |
| 6144 x 2560 | q4k | 9.011 | 7.15 | 3.306 | 6.6 |
| 6144 x 2560 | iq4xs | 8.800 | 7.32 | 3.233 | 6.7 |
| 640 x 2560 | q6k | 1.009 | 6.65 | 0.519 | 4.9 |

  **Finding 1:** the dense kernels are already at 90-94% of the measured practical peak at 2048 rows. The profile's "q80 ~4.0
  TFLOPS" (baseline in spec.md) is not reproduced by the microbenchmark: bottom-up q80 for the paste (48 x (2 x 9.06 + 3.48) + shexp
  down) is ~1.16 s vs 1.98 s attributed. Either the in-situ dispatch mix differs (the profile's 726 q80 dispatches exceed the 3 chunks x 96
  expected, so it contains other row counts / cycles) or in-situ effects (cache state, tails). Recoverable dense time in the
  microbenchmark is <= ~8%. Needs an in-situ profile with per-dispatch rows (T5) to resolve.
- moe_expert_load: 42.4 GB staged -> arena in 532 ms; read+write traffic ~ 85 GB / 0.53 s = 160 GB/s of ~220-240 practical, so the
  recoverable upper bound is ~0.15-0.2 s (writes are 8-byte stores 512 B apart, a layout cost).
- MoE expert kernels (4.4 s, 5.1 TFLOPS vs 7.7 peak) are the largest recoverable block (up to ~1.4 s). Expert formats in the packed file:
  gate/up IQ3_XXS (98 B / 256), down IQ4_NL (360 B per 640-elem row); expert tile = 32 rows (m32) => with ~40 routed rows per expert per
  2048-row chunk, every expert's weights are dequantized twice.

### Identity harness
- `SPLASH_BENCH_DUMP=<prefix>` in gguf-projection-benchmark (commit 2d956ca + live-rows fix) writes each case's live output bytes;
  `ident.sh` runs base metallib+base host vs candidate and `cmp`s. Dense candidate SIMDGROUPS=8 (256-row tile) is bitwise identical to
  base on q80 2560x6144 (R100, R2048) and q6k 640x2560 residual. Sabotage check of the harness: PENDING.
- MoE: `GGUF_MOE_DUMP=<prefix>` (+ `GGUF_MOE_PREFILL_ONLY`, `GGUF_MOE_ROWS`) in the scratch worktree's gguf_moe_benchmark.mm.
  Prototype M64 expert tile (Rows=64 instance of moe_expert_gguf / gate_up, moe_live_rows gains a 32 step) final output is bitwise
  identical to M32 at 512 rows (iq3xxs/iq4nl/q4k, flash-next shape). Timing: PENDING a quiet window.
  Risk: M64 pipelines took ~60 s each to compile on first use.

### T1 dense tile: negative result (quiet-window ABAB, 3 reps, median-of-5 each, base vs candidate; spread < 0.2% on base)
Candidate: GGUF_PREFILL_SIMDGROUPS 4 -> 8 (256-row tile, 256 threads, shared 64-col stage amortised over 2x rows). Bitwise identical to base
(ident.sh) but SLOWER everywhere: q80 2560x6144 R2048 9.06 -> 9.12-9.13 ms (+0.7%), R696 3.48 -> 3.65 (+5%); q80 2560x640 residual
0.994 -> 1.04 (+4.5%); q6k 10240x2560 15.21 -> 15.35 (+0.9%), R696 5.47 -> 5.35 (-2%); q4k 6144x2560 9.01 -> 9.22-9.31 (+2.4-3.4%).
Interpretation: the dense kernel is at 90-94% of the 7.7 TFLOPS practical peak; dequant amortisation is not its limiter. Reverted.
Harness sabotage check (dense): multiplying the epilogue acc by 1.01 in gguf_prefill_tile makes ident.sh print DIFF for both R100 and R2048
of q80 2560x6144 and exit 1; reverted.

### T4 MoE expert tile experiments (prototype tree wt-prefill-gpu-moe, not committed to the branch; files owned by spec 49)
Benchmark: gguf-moe-benchmark flash-next shape (2560x640, 512 experts, top 10), gate/up iq3xxs, down iq4nl, shared q4k, 2048-row random-routed
chunk, GPU ms per layer, quiet windows, interleaved, spread < 0.3%. Output bitwise identity of the final MoE output vs M32 at 512 rows: PASS
for both variants (dump compare); timing rows below.
- M64 expert tile (Rows=64 instance, matmul rows 8/16/32/64 by live rows): 38.34 -> 52.85 ms/layer (+37.8%). evidence/moe-m64-ab.txt,
  diff in evidence/moe-m64-prototype-negative.diff. Also ~60 s shader compile per pipeline.
- K step 64 in the staged MoE tile (GGUF_STAGED_STEP 32 -> 64; bitwise identical output): 38.34/38.34/38.32 -> 53.79/53.24/53.20 (+39%).
  evidence/moe-ks64-abab.txt.
- Identity fact: staged decode tile (K step 32) and dense prefill tile (K step 64) give bitwise equal rows (q6k 640x2560, 32 rows), so K-step
  grouping does not change bits here.
- Model: both slowdowns fit "dequant is ~20% of the m32 kernel, matmul ~80% at ~6.6 TFLOPS": halving dequant cannot pay for 60% more
  padded matmul rows (M64), and the larger stage/registers reduce occupancy (KS64). m32 expert kernels run 5.3 TFLOPS counted on live rows
  (201 GFLOP / 38.3 ms per 2048-row layer incl. shared expert) i.e. near their own tile floor.

### Floor analysis (R1 conclusion, stop clause of spec.md)
- Matrix work of the paste: ~55 TFLOP. At the measured practical peak (7.7 TFLOPS) that is 7.1 s; non-matrix GPU time (attention 0.55, GDN 0.41,
  indexer 0.30, expert load 0.53, conversions/hyper-connection/gather/combine ~1.0) is ~2.8 s of the 12.15 s. So the bit-exact floor with every
  matmul at 100% of peak is ~9.9 s; 9.5 s needs matmuls above peak. Dense kernels are measured at 90-94% of peak, MoE at ~80% of peak
  (matmul-bound) with no candidate that beat it. => A1 (<= 9.5 s) is NOT reachable by kernel tuning under the bit-exact/no-new-hardware rules.
- Remaining small items (not done): moe_expert_load bandwidth (<= 0.15-0.2 s, 160 of ~230 GB/s), shexp/hyper-connection fusions (<= ~0.3 s total),
  24-row MoE matmul step for tails (~3% of MoE). Together <= ~0.5 s (4%), well short of 2.6 s.
- Unexplained: profile's q80 1.98 s vs microbench bottom-up ~1.16 s. A per-dispatch (rows) in-situ profile would resolve it; not done (T5
  needs the model; serve-native was running the whole session).

## Coordinator follow-up 2026-11-16: T6, T2, T3, T7

### T6 in-situ vs microbench gap — RESOLVED: it was a bottom-up bookkeeping gap, not an in-situ penalty
Method: spec 49 harness `bench/run.py ... --scen paste5k` (BIN = fresh build of 565dced in `~/.kaplumba/dev/wt-prefill-gpu-t6`, with one local
diagnostic: SPLASH_GPU_OP_TRACE=<file> appends `name n grid us` per encoder run; not committed), env SPLASH_PREFILL_EXPERT_MAJOR=1,
ARENA_ROWS=2048, GROUP_CHUNKS=3, under caffeinate. Arms PROF (SPLASH_GPU_OP_TIMES) and PLAIN. evidence/t6/{run.log,trace.txt}. PROF rep 2
failed to load ("server died during load rc=0", the op-times dump printed by the dying process; busy engine), so n=1 per arm.
- Chunk rows are 2048, 2048 and 603 (grid x = 16, 16, 5 row tiles), not 3 x 1597.
- (a) clock/thermal: REFUTED. q80 2560x6144 R2048 back to back, 300 rounds (68 s, 7,500 projections): 7.11 TFLOPS in every 30-round block.
- (b) chunk row counts: R1597 would cost 6.88 TFLOPS (7.31 ms vs 6.83 at 1536, 9.06 at 2048) but the real chunks are 2048/603; per-dispatch in-situ vs
  microbench at the same grid: q80 16x40 9066 vs 9062 us; q6k 16x160 15361 vs 15207 (+1.0%); q5k 15309 vs 15297; q4k 16x96 9012 vs 9007; iq4xs 8799 vs
  8800; expert kernels per 2048-row layer-chunk 40 ms (in-situ, 4401 ms / (4699/2048 x 48)) vs 38.3 ms (microbench incl. gather/route). No penalty.
- (c) OP_TIMES overhead: TTFT PROF 16.2 s vs PLAIN 15.96 s (+0.24 s, +1.5%, n=1 each); attributed GPU 13.0 s vs 16 s wall: the other ~3 s is idle GPU
  (SSD waits), not slower kernels.
- (d) SSD traffic: REFUTED. q80 kernel loop while 8 threads read experts.bin F_NOCACHE at 4.81 GB/s for 45 s: 7.10 TFLOPS first/mid, 6.95 last
  window (min 6.92) vs 7.11 alone.
- (e) other host load: not separately measurable; the in-situ == microbench result makes it moot.
- Where the 1.6 s went: my bottom-up only counted ssm_out/attn_output and shexp-down q80. The trace shows the q80 kernel also runs the hyper-connection
  projections (16x160: N=10240, 194 runs x 1.9 ms = 372 ms; 16x5: 97 runs = 119 ms; 5x160 etc.) and q6k/q5k/q4k/iq4xs run at other N/K than assumed
  (16x256, 16x208, 16x192 grids). Every dense dispatch is at 90-94% of peak; there is no software-fixable in-situ loss.
- NEW FINDING (spec 49's code, not mine): in 565dced `moe_gather_rows` costs 713 ms (2256 runs, 316 us each, grid 1216x10) vs 82 ms in the earlier
  ec06375 profile (240 runs): the per-(subset, chunk) tag-filtered gather launches the full-capacity grid ~15 times per layer-chunk and most threadgroups
  exit. Total attributed 13.01 s vs 12.15 s: this +0.63 s is the whole regression. Proposal T8 below.

### T2 moe_expert_load — DONE, commit e157ed3, bit-identical
Change (gguf_repack.metal only): (1) moe_expert_load thread mapping: consecutive threads take consecutive rows of a 64-row plane tile for one group
(`n = t / (64 G) * 64 + t % 64`, `g = t % (64 G) / 64`), so a simdgroup's plane stores are adjacent instead of 512 B apart; (2) 16-bit source loads and
vector stores for IQ3_XXS, IQ3_S and IQ4_NL (byte loops before). Harness: dev/benchmarks/moe_load_benchmark.mm (80 experts a dispatch, real shapes
2560x640 / 640x2560, real row bytes; `MOE_LOAD_DUMP`).
Identity: arena bytes cmp-identical to base for iq3xxs/iq4nl, iq3s/iq4nl, iq2s/iq4nl, iq4xs/iq4nl, iq2xxs/q80, iq2xs/iq4nl, q4k|q5k|q6k/q80 (all valid
shapes; shapes with K=640 in 256-blocks are invalid and nondeterministic in both). Sabotage: swapping the IQ4_NL nibble halves -> DIFF on iq3xxs/iq4nl,
iq3s/iq4nl, iq2s/iq4nl (restored, metallib cmp-identical to the candidate). An earlier mapping-only candidate made IQ3_S 27% slower (byte-wise
gathers across 64 rows); fixed by the 16-bit loads: see numbers.
Before/after, ms per dispatch of 80 experts, quiet ABAB x3 (evidence/moe-load-abab.txt), spread < 1.5%:

| gate/up / down | base | candidate | change |
|---|---|---|---|
| iq3xxs / iq4nl (17.4k of 73.7k idx entries are iq3xxs gate/up) | 2.65 | 1.76 | -33% |
| iq3s / iq4nl | 3.36 | 1.98 | -41% |
| iq2s / iq4nl | 2.36 | 1.76 | -25% |
| iq4xs / iq4nl | 3.435 | 3.061 | -11% |

Byte-weighted over experts.bin (iq2s 20.5k, iq3xxs 17.4k, iq3s 10.2k, iq4xs 1k gate/up entries + iq4nl 20k down) the in-situ 570 ms should drop to
roughly 0.36 s (about -0.2 s); iq3xxs now moves 174 MB read + 174 MB written in 1.76 ms = ~198 GB/s, at the bandwidth floor. In-situ confirmation needs
a model run (not done; decode not affected, the function is load-only; moe_expert_load also serves decode streaming, where it can only get faster).

### T3 fusions — analysed, not implemented
Hyper-connection kernels are bandwidth-bound already: norm_loaded 608 us for 84 MB read + 21 MB written = 173 GB/s; combine 676 us for 84 MB read +
84 MB written = ~250 GB/s; mix 355 us. Total of the three families is 0.37 s; only removing passes helps, i.e. fusing combine(layer L) into the next
norm (saves one 84 MB stream read, ~55 ms) which needs HyperConnection.cpp / Runtime call-site changes (spec 49's files) for <= 0.1 s. gguf_float_bf16_f32
(router, 190 ms) runs at 1.34 ms for 2048 x 2560 x 512 = 5.4 GFLOP = 4 TFLOPS: a tile-shape question for the float path, not a fusion; unexplored.

### T7 dead last-layer compute — PROPOSAL ONLY (files owned by spec 49)
Not edited. Touchpoints to inspect: model/ModelDescriptor.mm:712 (target_layer_ids parse), model/QwenTarget.hpp:106-169 (captureLayers /
QwenTargetGeometry), model/Runtime.cpp:3570 (`passLayers(plan, items, prefillPasses())`) and :4060 (prefillPasses). Idea: for prompt rows other than the
last, skip the post-mixer work of layer 47 (ssm_out/attn_output, hc combine, shexp, routed MoE and its expert reads), keeping the KV/GDN state writes. A
caution found in this session: the routed experts of layer 47 are 1/48 of the 42 GB of streamed bytes and ~1/48 of the expert GPU time (0.09 s) plus 1/48
of dense q80/q6k etc. (~0.05 s), so the gain is ~0.15-0.2 s of GPU and ~0.9 s of SSD time at 4.7 GB/s if the paste really is SSD-bound.

### T8 (new, proposal for spec 49's owner): moe_gather_rows launch shape
565dced: `moe_gather_rows` 2256 runs, 713 ms (316 us each), grid (1216 tiles, 10 parts) per subset per chunk. Previously 240 runs, 82 ms. Options that keep
bytes identical: launch the gather once per (layer, chunk) over all tiles (its output is just a gathered copy; the tag filter only decides which tile
rows are consumed), or size the grid by the subset's tile count with an indirect grid like moe_expert_load. Expected saving ~0.6 s of GPU time.
