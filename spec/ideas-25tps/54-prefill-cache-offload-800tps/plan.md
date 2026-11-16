# Technical Plan — spec/ideas-25tps/54

## 1. Architecture & Data Flow

### 1.1 Cache Lending and GPU Blit (R1 & R2)
During normal token decoding, the expert cache retains ~8.5 GB of model weights in unified memory. When a long prefill command arrives:
1. `Runtime::sizePrefill` measures intermediate scratch required for the prompt tokens plus staging buffer expansion (320 places).
2. `ExpertStore::lendSlots` is called. It calculates the necessary reduction fraction and reduces pool sizes, offloading experts down to the floor count (40 slots, ~1.5 GB).
3. The retained ~7 GB of memory is preserved. Instead of 8 CPU worker threads performing `parallelCopy` (which takes ~450 ms of CPU time and triggers thermal/bus contention), `MetalBackend::copyBuffers` submits an asynchronous hardware blit command via `MTLBlitCommandEncoder` on a dedicated copy command queue (`splash-copies`).
4. Prefill runs with expanded staging buffers (320 places) and full scratch memory.
5. Upon prompt completion, `Runtime::restoreLentSlots` triggers restoration of the pool allocations and expands the staging back, copying retained planes back onto the GPU blit engine.

### 1.2 Listed Passes and Paired-Tile MoE Execution (R3)
Profiling in spec 52 showed that MoE expert matrix multiplications take 4.34 s of GPU time.
- Currently, `moe_expert_gguf_m32` dispatches over all potential tiles, and threads exit early if a tile is not mapped to the active subset.
- The new path creates a host-written list of active work items (`passList`) and indirect grid (`passGrid`).
- For work items containing two tiles for the same expert (`MOE_PASS_ITEM_PAIR`), `moe_pair_steps` dequantizes each column block of weights only once and executes matmuls for both tile rows `R1` (32) and `R2` simultaneously against threadgroup staging memory.
- This halves the dequantization bandwidth requirement for paired tiles.

### 1.3 Subsystem Touchpoints

- `runtime/metal/MetalBackend.hpp`, `runtime/metal/MetalBackend.mm`:
  - `copyBuffers(std::span<const BufferCopy> copies)`: Dedicated blit queue execution.
- `runtime/model/ExpertStore.cpp`, `runtime/model/ExpertStore.hpp`:
  - `resizePools`: Hook `SPLASH_RESIZE_GPU_COPY` to dispatch via `backend.copyBuffers`.
  - `lendSlots` / `restoreLentSlots`: Manage floor and staging place growth.
- `runtime/metal/abi/MoE.h`:
  - Define `MOE_PASS_ITEM_TILE` and `MOE_PASS_ITEM_PAIR`.
- `runtime/metal/kernels/shared/moe_gguf.metal`:
  - Implement `moe_pair_steps` and template instances for `moe_expert_gguf_m32l_*`.
- `runtime/ops/MoE.cpp`, `runtime/ops/MoE.hpp`:
  - Implement `addRoutedSubset` listed pass mode dispatch.

## 2. Sequencing & Dependencies

1. **Task 1**: Land verified GPU blit copy (`SPLASH_RESIZE_GPU_COPY=1`) and cache resize changes from `wt-combo` into `agent/gpufloor`.
2. **Task 2**: Complete compilation and unit testing of `moe_expert_gguf_m32l_*` paired execution in `wt-gpufloor`.
3. **Task 3**: Run 4/4 greedy identity verification and deliberate sabotage testing to prove zero quality loss.
4. **Task 4**: Benchmark interleaved ABAB comparisons (base vs GPU copy vs listed/paired MoE) on 4.7k and 7.2k tokens.
5. **Task 5**: Measure decode tokens/sec across multi-turn chats to prove no decode regression.

## 3. Risks & Fallbacks

- **Metal Copy Failure**: If blit encoder fails while a command is active, fall back to `parallelCopy` on CPU.
- **Divergence in Matmul Rounding**: Floating-point accumulation ordering across paired tiles must strictly match within tolerance and yield identical top logits.
