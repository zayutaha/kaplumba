# Spec 65: paste5k prefill toward ~8 s (exact)

## Goal
Cut paste5k TTFT from ~12.3 s (installed load-62 build; ~11.5 s with the accepted P3.1 CPU split) toward ~8 s
(~600 tok/s), with bitwise-identical output. User approved the plan on 2026-11-18. The basis is spec 64 (X1-X3):
storage floor ~6.0 s; routed experts 4.48 s on the GPU at 4.94 TFLOPS in the paste trace (5.6-5.8 in the 2048-row
microbench) vs ~7.1 dense; the CPU sustains 1.6-1.75 TFLOPS on whole exact jobs without slowing the GPU.

## Restrictions
Bitwise-identical output on the 6 ident.py prompts (fixed verify rows). Peak phys_footprint ≤ baseline + 500 MB.
Decode not slower. No new hardware. C++/ObjC++/Metal only in the engine. New behaviour behind SPLASH_* flags, default
off, until accepted. All builds/runs via gpujob, with env inside the command. ABAB ≥ 5, medians + spread, on a quiet
machine (record swap and the other jobs running).

## Steps (each measured; stop a step that doesn't pay)
- S1 Faster routed-expert GEMM kernels (Fable plan #1 + #2): full M tiles plus specialised small tails sized to the
  real per-expert row histogram, cooperative dequant into threadgroup memory reused across the M tile, same
  per-output K order as today's moe_expert_gguf_m32l_* kernels (bitwise-equal outputs).
  - S1a: microbenchmark only (dev/benchmarks/moe_cpu_gpu_bench.mm, agent/radical-64b). Real weights, uniform and
    real-skew routing. Gate: bitwise equal to m32l; useful TFLOPS ≥ 6.5 (vs 5.6-5.8). Kill: < 6.2.
  - S1b: integrate behind a flag; paste5k ABAB; 6-prompt identity; decode unchanged.
- S2 Whole independent CPU jobs (shared expert, then more dense projections), concurrent with GPU routed experts,
  using the existing exact cpuMatmulBf16, one sync per job.
- S3 Hide or remove the expert slot copy (moe_expert_load 0.65 s GPU) and bf16→f32 conversions (0.17 s).
- S4 Scale check at paste8k, ~16k and the other prompts (spec 64 user requirement).

## Acceptance
Each step's ABAB result with identity, memory and decode gates; the combined build's paste5k TTFT.
