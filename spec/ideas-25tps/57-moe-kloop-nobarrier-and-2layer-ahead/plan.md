# Plan — spec/ideas-25tps/57

## Architecture and Data Flow

```text
Today (With Barrier):
K-Loop Step 0: [Dequantize 32 cols] -> [SIMD BARRIER] -> [Matmul Accumulate] (stall)
K-Loop Step 1: [Dequantize 32 cols] -> [SIMD BARRIER] -> [Matmul Accumulate] (stall)

Goal (No-Barrier Pipelined):
K-Loop Step 0: [Dequantize Buffer 0] --------> [Matmul Buffer 0]
K-Loop Step 1: [Dequantize Buffer 1 in Lockstep] -> [Matmul Buffer 1] (0 stalls!)
```

### Module Touchpoints

1. **`runtime/metal/kernels/shared/moe_gguf.metal`**:
   - `moe_pair_steps`:
     In `moe_pair_steps`, each simdgroup already stages into its own private region of threadgroup memory (`stage + simd_group * kStagedSimdgroupStage`).
     Because all 32 lanes in an Apple Silicon simdgroup execute in lockstep, lane-to-lane synchronization within the same simdgroup is implicit when lanes stage independent columns and read via `matmul2d`.
     Double-buffering between `stage + 0` and `stage + KS * Cols` eliminates the need for `simdgroup_barrier` inside the K loop.
     Retain only the single final barrier at the end of the loop (`simdgroup_barrier(mem_flags::mem_threadgroup)`).

2. **`runtime/model/PrefillExpertMajor.hpp` & `ExpertStore.cpp`**:
   - Expand prefetch lookahead queue from 1 layer to 2 layers ahead during `PrefillExpertMajor`.
   - Ensure staging allocation reserves 2 layers of slots without exceeding 15.4 GiB limit.

### Sequencing and Dependencies

1. **Task 1**: Implement no-barrier K-loop in `moe_pair_steps` in `wt-gpufloor`. Verify clean build of `splash.metallib`.
2. **Task 2**: Identity verification with `ident.py` (confirming 4/4 exact matches).
3. **Task 3**: Deliberate sabotage verification per AGENTS.md §3.4.
4. **Task 4**: 2-layer-ahead SSD prefetching integration & clean build.
5. **Task 5**: Interleaved ABAB speed & footprint benchmark.

### Requirement Mapping

- R1 (No-barrier K-loop) $\to$ Task 1
- R2 (Both passes) $\to$ Task 1
- R3 (2-layer prefetch) $\to$ Task 4
- R4 (Sabotage & Acceptance) $\to$ Task 2, 3, 5
