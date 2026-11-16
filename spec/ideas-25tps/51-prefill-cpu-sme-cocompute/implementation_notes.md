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
