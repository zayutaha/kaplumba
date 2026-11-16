# Implementation Notes — spec/ideas-25tps/57

## 2026-11-16 Setup & Baseline

- Baseline state: `wt-gpufloor` at clean commit `fff1c9d`.
- Baseline measured performance: 4.7k-token prompt TTFT 12.55 s (375+ tok/s), 7.2k prompt 20.41 s (351 tok/s), peak physical memory 15.42 GiB.
- Reference technique: `reference/omlx` (`omlx/custom_kernels/bonsai/csrc/quantized.h`), where double-buffered simdgroup execution runs without inner-loop threadgroup barriers because lanes execute in hardware SIMD lockstep.
- Target: Remove the inner-loop `simdgroup_barrier` in `moe_pair_steps` to eliminate GPU pipeline bubbles, boosting MoE TFLOPS from 5.1 toward 7.0 TFLOPS.
