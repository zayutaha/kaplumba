# Implementation Notes — spec/ideas-25tps/56

## 2026-11-16 Setup & Baseline

- Baseline engine state: `agent/gpufloor` commit `fff1c9d` in `wt-gpufloor`.
- Baseline measured performance: 4.7k-token paste TTFT 12.55 s (375+ tok/s), 7.2k paste 20.41 s (351 tok/s), peak physical footprint 15.42 GiB.
- Reference implementation: `wt-prefill` (commit `82d2daa` on `agent/prefill`), which demonstrated 2.7–3.2 TFLOPS CPU GEMM on Apple SME coprocessors.
- Key improvements in spec 56 over spec 51:
  1. Dense-only splitting (no MoE complexity or SSD disk read interference).
  2. Fixed 12% CPU column split to ensure the CPU completes in ~38% of the GPU's time window, eliminating GPU wait states.
  3. Pre-allocated 128 MB shared buffer via `mmap` / `MTLResourceStorageModeShared` to prevent heap fragmentation.
  4. Automatic 5 ms latency fallback guard.
