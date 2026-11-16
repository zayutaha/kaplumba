# implementation notes — spec/ideas-25tps/51

## Coordinator facts (2026-11-16)
- bench/cpugemm.c: `clang -O3 -o cpugemm cpugemm.c -framework Accelerate; ./cpugemm M N K reps` (row-major A[M×K] ×
  B[N×K]^T, fp32). 2048x2560x6144: 3.17-3.20 TFLOPS; 2048x10240x2560: 2.93 TFLOPS. 10 P-cores + 4 E-cores.
- bench/concur.sh: GPU sg-peak-benchmark (spec 50, ~/.kaplumba/dev/wt-prefill-gpu/build/engine-tests/sg-peak-benchmark)
  alone 7.71 TFLOPS; with CPU sgemm concurrently 7.70 GPU + 3.20 CPU. Overlap window was short (a few s) — sustained
  test is T0.
- Dense param inventory (spec 50 bench/ggufls.py): GDN attn_qkv 2560→10240 ×36 (q6k/q5k/q4k/iq4xs), ssm_out 6144→2560
  ×36 q8_0, attn_gate 2560→6144 ×36, attn_q 2560→12288 ×12, attn_output 6144→2560 ×12 q8_0, hc_{attn,ffn}_{down,up}
  bf16 10240↔320 ×48, shexp gate/up 2560→640, down 640→2560 ×48, router 2560→512 bf16 ×48.
- GPU prefill kernels stage through `threadgroup half` (gguf_linear.metal GGUF_PREFILL_TABLES) — UNVERIFIED whether inputs are rounded to half; check in T1. The CPU path in fp32
  is at least as precise; difference is rounding-level.

## T0 results (coordinator, 2026-11-16 14:30-14:45, box quiet, no serve-native)
- Build: `xcrun -sdk macosx clang -O3 -DACCELERATE_NEW_LAPACK dev/benchmarks/cpu_sgemm_t0.c -framework Accelerate -o build/engine-tests/cpu-sgemm-t0` (wt-prefill-gpu 2e7b03d).
- Sustained, random operands: CPU alone 2048x2560x6144 3.24-3.28 TFLOPS every second for 20 s. GPU sg-peak 160 rounds alone 7.51 (sg_fma) / 7.40 (mpp).
  BOTH concurrently for ~40 s: GPU 7.54 / 7.43 and CPU 3.235-3.254 every 5 s -> **no power/thermal interaction over 40 s**.
- Thread scaling (VECLIB_MAXIMUM_THREADS, 2048x6144x2560): 1 -> 1.59, 2 -> 3.23, 4 -> 3.31, 10 -> 3.23 TFLOPS: one SME unit per P-cluster, 2 clusters;
  **2 threads saturate it**, leaving 8 P-cores + 4 E-cores for dequant / host / SSD readers.
- Slice sweep at 2048 rows: 2.7-3.4 TFLOPS for every real slice shape (N 640..12288, K 320..6144); only N=64,K=10240 drops to 1.85. At 603 rows 2.5-3.06.
- Not yet measured: CPU dequant throughput per format from the engine's plane layout, MTLSharedEvent round trip, SSD rate while CPU busy.
- Budget (coordinator estimate): dense matmul ~34.7 TFLOP / paste, GPU ~4.9 s of it. A per-projection column split at the rate ratio (CPU ~30%) saves ~1.45 s GPU
  with no pipelining; pipelining CPU projections of chunk c+1 under the GPU's MoE of chunk c could move ~50% (save ~2.4 s).

## T1+T2 as built (coordinator, 2026-11-16 ~14:40; engine worktree ~/.kaplumba/dev/wt-prefill, uncommitted until the smoke passes)
Design changed from plan.md: dequant on the GPU instead of the CPU (exactness for free: the production dequantizer's
fp16 values), CPU-side fp32 GEMM.
- `runtime/metal/kernels/shared/cpu_split.metal`: `cpu_split_dequant_<fmt>` (all QUANT_FORMATS): one thread per (column, group
  of 32) via `dequant32<F>` (kernels/common/gguf_staged.h, the same routine the prefill tile stages with), fp16 rows [cols][K]
  natural element order (dequant32 stores elements 4c..4c+3 at dst+4c and 16+4c.. at dst+16+4c). Params reuse GgufDecodeParams
  {input_size=K, out_stride=columns, out_offset=first column}.
- `runtime/ops/CpuPrefillSplit.{hpp,cpp}`: singleton configured in engine/RuntimeResources.mm after backend creation, off unless
  `SPLASH_PREFILL_CPU_SHARE` in (0, 0.9); `SPLASH_PREFILL_CPU_MIN_ROWS` (512), `SPLASH_PREFILL_CPU_MIN_COLUMNS` (1024).
  begin(): dequant dispatches for each slice into one Shared fp16 buffer ("cpu-split-weights"), then graph.hostDeferred(work);
  caller adds the GPU dispatches over the leading columns, then graph.resume(). work(): bf16->fp32 input (dispatch_apply_f, 8 blocks),
  fp16->fp32 weights, cblas_sgemm (Accelerate, SME), fp32 -> bf16 round-to-nearest-even (+ residual for EpResidual) into the output
  columns. CPU fp32 scratch (a_, b_, c_) kept between commands (memory: see T4).
- `runtime/ops/LinearGguf.cpp` addGgufPrefill: plain path (EpNone, no planeInputs): per segment gpuColumns() = floor(N*(1-share)/64)*64;
  params.cols reduced; residual path (EpResidual, no planeInputs): groups.y reduced. UpWithGate / GateUp / planeInputs / float segments
  never split.
- Makefile: CpuPrefillSplit.cpp in ENGINE_CPP_SOURCES, `-framework Accelerate` in ENGINE_LINKFLAGS.
- Builds clean (-Werror). Smoke: bench/s1.sh (paste5k, C = share 0.3 vs B = off, interleaved x2) -> evidence/s1.
- t7 baseline for comparison (spec 49 evidence/t7, expert-major, 3 reps): paste5k 4,699 tok 17.0/17.05/17.25 s; paste8k 7,179 tok
  21.71/21.76/21.78 s (~330 tok/s); follow-up 2.04-2.26 s; fp peak 15.49 GB (base engine 15.26) -> the EM default still +0.23 GB.

## Smoke results (2026-11-16, wt-prefill uncommitted build; evidence/s1, s2, s3)
- s1 (whole-matrix scratch, share 0.3 vs off, interleaved x2): paste5k 16.14/15.95 vs 16.87/16.71 s; fp peak 15.40/15.42 vs 15.05.
- s2 greedy identity (spec 49 ident.py, 4 prompts incl. paste5k): share 0.3 == off, all md5 equal. Share sweep with log:
  0.4 -> 17.18 s (CPU becomes the critical path: host 5.41 s, gemm 2.98 TFLOPS); 0.2 -> 16.04 s (host 2.84 s). 0.3 run failed to
  load (system pressure critical at load: another process had memory at that moment; not reproduced).
- s3 (blockwise 1024x1024 scratch + 1 s idle release): identity share 0.25 == off (4/4). ABAB x2 paste5k B(off) 17.01/17.44 vs
  C(0.25) 16.55/16.45 (-0.7 s, ~4%); follow-up unchanged (rows < 512: no split). CPU: 700 jobs, host 4.18 s, gemm 3.59 s at
  2.55 TFLOPS (blocking cost: whole-matrix gave 2.95), convert 0.34 + store 0.26 s.
- MEMORY FAIL so far: C peak 15.41 vs B 15.18 GB; steady (after paste, scratch released per log) 14.86 vs 14.67 -> ~0.19 GB persists.
  Probe m1 (footprint by category at ready / after paste) running to locate it.

## Memory fix (evidence/m1, m2; engine commit 82d2daa on agent/prefill)
- m1 (footprint categories): the +0.19 GB that stayed after a paste was **Malloc Large** (+120 MB already at "ready": a startup
  prefill splits too). std::vector free() of 40-90 MB blocks is NOT returned by libmalloc (scratchpad acc.c: footprint unchanged after
  free and malloc_zone_pressure_relief); mmap/munmap returns it (acc2.c: 102 MB -> 14 MB; Accelerate itself keeps ~12 MB).
- Scratch is now mmap'd (CpuPrefillSplit::Scratch), released 1 s after the last job. m2: idle C 14.30 vs B 14.29, steady after paste
  14.58 vs 14.55, peak 15.19 vs 15.05 GB (base engine 15.26). Peak scratch at 1024 blocks 89.4 MB (a K~10k projection splits) +
  21 MB fp16 weights buffer. s4 measures 512 blocks (~45 MB) vs 1024 for speed and peak, plus the sabotage identity.

## 2026-11-16 15:16 system hang (two models loaded at once) and the harness lock
- 15:16:50 s4.sh (B_r1) and spec 52's harness (t2c S320_1) both polled `pgrep serve-native`, saw none, and launched in the same
  second; both died "footprint guard tripped: sample stale" while the Mac thrashed; audio broke, user force-restarted.
  The Splash engine has NO single-model lock (only CacheDirectory flock); AGENTS.md §10's exit-75 lock is the old Rust engine's.
- Fix: spec/ideas-25tps/bench_common/modellock.py — flock on ~/.kaplumba/model-run.lock held by the harness (O_CLOEXEC: the server
  child never holds it), then waits out any stray serve-native. Wired into spec 49 and spec 52 run.py/ident.py start()/stop().
  Tested without a model: 2 and 3 simultaneous holders serialize (0 / 5.1 / 10.1 s), kill -9 of a holder frees it at once.
- s4 partial: sabotage build (CPU columns shifted by one) ident mid/paste5k md5 aaaff0.../8b3f2a... != good f9ffc9.../47452f... ->
  identity test detects a wrong CPU slice. ABAB of s4 did not run.
