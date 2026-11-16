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
