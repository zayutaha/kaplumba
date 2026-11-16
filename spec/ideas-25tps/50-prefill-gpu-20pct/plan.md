# plan — spec/ideas-25tps/50

## Code base and ownership

Worktree `~/.kaplumba/dev/wt-prefill-gpu`, branch `agent/prefill-gpu`, from `ec06375` (spec 49 T1/T2a,
branch agent/prefill in the Splash repo of `~/.kaplumba/dev/wt-prefill`). Own build dir.

**Owned files (this spec only):** `runtime/metal/kernels/shared/gguf_linear.metal`,
`runtime/metal/kernels/common/gguf_tile.h` / `gguf_staged*.h` / `gguf_sgmatrix.h` (prefill tile paths),
`runtime/ops/LinearGguf.cpp`, `runtime/metal/abi/Gguf.h`, `runtime/metal/kernels/shared/gguf_repack.metal`
(moe_expert_load), `runtime/metal/kernels/shared/hyper_connection.metal`, `runtime/metal/kernels/shared/gguf_float.metal`,
`dev/benchmarks/gguf_projection_benchmark.mm`, `dev/benchmarks/gguf_moe_benchmark.mm` (or new benchmark files).
**Not owned (spec 49's agent):** `runtime/model/*`, `runtime/ops/MoE.*`, `runtime/engine/*`,
`runtime/metal/kernels/shared/moe*.metal`, `runtime/metal/abi/MoE.h`. MoE expert kernel changes (R2 item 2)
must be proposed in implementation_notes.md and coordinated through the coordinator before editing moe_gguf.metal.

## Approach

1. T0 peak + per-kernel efficiency: microkernel for simdgroup_matrix FMA peak; run
   `gguf_projection_benchmark` at the real shapes (q80 6144→2560, 640→2560; q6k 2560→10240 etc.) with rows
   2048/4792; `gguf_moe_benchmark` at ~94 rows/expert IQ3_S. Record TFLOPS vs peak, recoverable ms.
2. Kernel work per candidate, bit-exact:
   - Prefill tile (128 rows × 64 cols, 4 simdgroups, K step 64; abi/Gguf.h:13-30): try more columns per
     threadgroup (amortize activation loads), larger K step, double-buffered weight stage, fewer barriers —
     per-element K order unchanged (same simdgroup_multiply_accumulate sequence along K).
   - q80 specific dequant path; shexp down (K=640) may want a different split.
   - moe_expert_load: 42 GB repacked in 532 ms ≈ 80 GB/s read; memory-bound op (read 42 + write ~50 GB)
     could approach 200+ GB/s → ~0.35 s. Vectorized stores, more work per thread.
   - Fusions: hyper_connection_* + conversions (gguf_float_bf16_f32) where order of ops per element is
     unchanged.
3. Identity: kernel_identity / benchmark compare output bitwise vs the old kernel (kept as `_ref` build or
   from base worktree) on real weights; sabotage proves the comparison fails.
4. End-to-end: build spec 49 branch + these commits (cherry-pick onto a temp branch), run
   `SPLASH_GPU_OP_TIMES` paste profile and spec 49 `bench/ident.py` when no other model process runs.

## Risks

- Kernels already tuned on M5 Pro; M4 Pro may differ — measure here.
- Bit-identity forbids changing accumulation order; some speedups (split-K) are therefore excluded.
- Shared decode kernels: any change in shared headers must be re-verified on decode shapes.

## Requirement → task

R1→T0; R2→T1–T4; R3→T5; R4→T5.
