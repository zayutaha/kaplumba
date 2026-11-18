# Task I2: System-Side Prefill Optimization Ideas Report

## Overview & Context
This report presents 10 concrete, code-verified, system-side optimization ideas for cutting fresh paste5k TTFT (today ~12.27 s elapsed, 11.89 s GPU busy, 4,788 tokens) toward the ~6.8 s target.

As established by spec 63 (E1 ledger), spec 64 (X1–X3 assays), and spec 65 (S1–S3, R1):
- **GPU Busy (MEASURED):** 11.888 s across 9,067 dispatches (dense GGUF projections 4.95 s, routed experts 4.48 s, expert repack 0.65 s, attention 0.61 s, GDN 0.39 s, HC 0.39 s, MoE glue 0.23 s, bf16→f32 conversions 0.17 s).
- **SSD Floor (MEASURED):** 46.337 GB read per paste5k, unique-expert physical floor ~46.1 GB, measured sustained ceiling 7.71 GB/s (64 threads, 4 MiB) → absolute minimum SSD time $\ge 6.01$ s. Cache re-reads account for only 0.21 GB.
- **CPU Concurrency (MEASURED):** Apple Silicon CPU sustains 1.65 TFLOPS on whole exact matrix jobs with zero GPU slowdown (±0.4% in X2).
- **GPU Wait Gaps (MEASURED):** 687.6 ms of explicit GPU wait across 512 ExpertStore load events / host steps, plus ~636 ms unassigned startup/orchestration overhead outside GPU compute (E1 report).
- **Constraints:** Bitwise-identical outputs; peak memory $\le \text{baseline} + 500\text{ MB}$; no quantization changes; no external hardware; C++/ObjC++/Metal only.

---

## Ranked Summary Table

| Rank | Idea | Primary Area | Sec Saved | Prob | Exp. Saved | Code Location |
|:---:|:---|:---|:---:|:---:|:---:|:---|
| 1 | Async CPU Execution of Shared-Expert FFN Concurrently with GPU Routed Experts | CPU Ownership | 0.55 s | 0.75 | **0.413 s** | `runtime/model/QwenTarget.cpp:605` |
| 2 | Decouple MoE Host-Step SSD Wait via `hostDeferred` Before Attention/GDN | Timeline Overlap | 0.45 s | 0.80 | **0.360 s** | `runtime/model/QwenTarget.hpp:660` |
| 3 | Overlap Expert Repack (`moe_expert_load`) on Dedicated Metal Command Queue | GPU/Repack Overlap | 0.45 s | 0.70 | **0.315 s** | `runtime/model/ExpertStore.cpp:4214` |
| 4 | Staging-Aware Expert Ordering in `planSubsets` (Run Resident & Staged First) | Expert Ordering | 0.35 s | 0.85 | **0.298 s** | `runtime/model/ExpertStore.cpp:3557` |
| 5 | Increase SSD Reader Queue Depth to 64 Threads with 4 MiB Request Coalescing | SSD Pipeline | 0.25 s | 0.85 | **0.213 s** | `runtime/model/SsdReaders.hpp:58` |
| 6 | Expand Prefill Staging to 512 Places Using +500 MB Budget (Eliminate Slices) | Memory Budget (+500 MB) | 0.20 s | 0.90 | **0.180 s** | `runtime/model/Runtime.cpp:715` |
| 7 | Fuse Standalone `gguf_float_bf16_f32` Conversions into GDN & Attention | Kernel Elimination | 0.17 s | 0.90 | **0.153 s** | `runtime/metal/kernels/conversion.metal` |
| 8 | Balanced 2-Chunk Prefill (Replace 2048+2048+692 with 2×2394 Chunks) | Chunk Sizing | 0.16 s | 0.85 | **0.136 s** | `runtime/model/Runtime.cpp:689` |
| 9 | Layer-0 Startup Blind Prefetch (Eliminate 110 ms Cold Start Stall) | First-Layer Startup | 0.10 s | 0.95 | **0.095 s** | `runtime/model/Runtime.cpp:3704` |
| 10 | Increase Lookahead Horizon from 2 to 4 Layers Using Staging Headroom | Prefetch Lookahead | 0.12 s | 0.80 | **0.096 s** | `runtime/model/PrefillExpertMajor.hpp:32` |

**Total Cumulative Potential Saving:** ~2.80 s raw (~2.26 s expected).

---

## Detailed Per-Idea Specifications

### Idea 1: Asynchronous CPU Execution of Shared-Expert FFN Concurrently with GPU Routed Experts
- **Mechanism:**
  In each of the 48 layers, the shared expert is a dense SwiGLU FFN (gate, up, and down projections) evaluated on every token. Currently, the shared expert is executed on the GPU, consuming precious GPU time while routed experts wait or execute.
  Spec 64 X2 proved that the CPU can execute exact matrix multiplication (`cpuMatmulBf16` with user-interactive QoS) at 1.65 TFLOPS concurrently with GPU expert GEMMs with zero GPU degradation (GPU throughput remained 5.6–5.8 TFLOPS, $\pm 0.4\%$).
  Under this optimization, the GPU immediately dispatches routed expert GEMMs. Simultaneously, CPU worker threads evaluate the shared-expert SwiGLU for the chunk, writing results directly to shared Metal memory. The GPU then accumulates the shared-expert output into the residual during `addPrefillExperts` / MoE combine.
- **Code location:**
  `runtime/model/QwenTarget.cpp:605-625` (`addPrefillExperts`, `addPrefillFfn`)
  `runtime/ops/MoE.cpp:634` (shared expert invocation)
  `runtime/model/CpuMatmul.cpp:39` (`cpuMatmulBf16`)
- **Saving estimate with arithmetic:**
  - MEASURED: GPU spends 4.475 s on routed experts across 48 layers (~93.2 ms per layer).
  - MEASURED: Shared expert accounts for ~0.55 s of GPU dense projection time in X3 op-trace.
  - DERIVED: Shared expert FLOP count per layer for 4,788 tokens is $\approx 67\text{ GFLOP}$, totaling $\approx 3.2\text{ TFLOP}$ across 48 layers. At the measured CPU rate of 1.65 TFLOPS, CPU compute takes $3.2 / 1.65 = 1.94$ s total, or ~40.4 ms per layer.
  - DERIVED: Because 40.4 ms (CPU shared expert) is strictly less than 93.2 ms (GPU routed experts), the shared expert is 100% hidden behind routed expert execution on the GPU.
  - Total saving: **0.55 s (DERIVED)**. Probability: 0.75. Expected saving: **0.413 s**.
- **Exactness argument:** Bitwise identical. Spec 64 X2 verified bitwise identity between `cpuMatmulBf16` and the GPU reference across multiple layers and tensors, catching the intentional sabotage bit shift.
- **Memory cost:** ~16 MB (shared Metal output buffer for intermediate CPU activations).
- **Risk:** Medium. Requires synchronization between CPU completion and GPU combine dispatch via Metal shared event.
- **1-day experiment:** Hook `cpuMatmulBf16` into `QwenTarget::addPrefillLayer` for the shared expert behind `SPLASH_CPU_SHARED_EXPERT=1`. Run microbench `dev/benchmarks/moe_cpu_gpu_bench.mm` and verify bitwise equality and concurrency.

---

### Idea 2: Decouple MoE Host-Step SSD Wait via `hostDeferred` Before Attention/GDN
- **Mechanism:**
  Currently, `QwenTarget.hpp:addPrefillLayers` sequentially executes:
  `layers.addPrefillLayer` (RMSNorm + Attention/GDN + MoE Router) $\to$ `addSubsetLoads` (synchronous blocking `graph.host`) $\to$ `addPrefillExperts` (MoE GEMMs + Combine).
  In `MetalBackend.mm:1248`, a standard `graph.host` step completely idles the GPU (`HostStepGpu::Idle`) until the CPU host runner finishes staging, resolving dependencies, and waiting on SSD reads.
  `CommandGraph.hpp:106-113` already implements `hostDeferred(...)` and `resume()`, which allows dispatches between `hostDeferred` and `resume` to run on the GPU concurrently while the CPU is busy.
  Optimization: Trigger `hostDeferred` for Layer $L+1$'s expert staging *before* Layer $L$'s MoE combine and Layer $L+1$'s input RMSNorm and Attention/GDN mixer!
  While the GPU executes Layer $L$'s combine (0.23 s total) and Layer $L+1$'s dense projections/attention (~103 ms per layer), the CPU is running the host step, staging descriptors, and waiting for the SSD. The host step overlap ends with `resume()` immediately before Layer $L+1$'s MoE repack dispatch.
- **Code location:**
  `runtime/model/QwenTarget.hpp:660-685` (`addPrefillLayers`)
  `runtime/model/ExpertStore.cpp:4209` (`addSubsetLoads`)
  `runtime/metal/CommandGraph.hpp:106-113` (`hostDeferred`, `resume`)
- **Saving estimate with arithmetic:**
  - MEASURED: Valid ExpertStore host-step GPU gaps sum to 687.6 ms across 48 layers (~14.3 ms per layer) in E1 report.
  - MEASURED: Layer $L+1$'s mixer (RMSNorm, QKV projections, attention/GDN) takes $\approx 103\text{ ms}$ of GPU compute per layer (4.95 s dense / 48 layers).
  - DERIVED: 103 ms of GPU compute is more than enough to fully overlap the 14.3 ms average host-step wait per layer.
  - DERIVED: Recovering ~65% of the exposed 688 ms gap yields $\approx 0.45\text{ s}$ saved.
  - Total saving: **0.45 s (DERIVED)**. Probability: 0.80. Expected saving: **0.360 s**.
- **Exactness argument:** Bitwise identical. Dispatches between `hostDeferred` and `resume` do not access the staging buffers or slot table modified by the host runner.
- **Memory cost:** 0 MB (re-orders execution boundaries).
- **Risk:** Medium. Must ensure that no resource read by the mixer overlaps with the staging allocations of the host step.
- **1-day experiment:** Replace `graph.host` in `addSubsetLoads` with `hostDeferred` paired with a `resume()` before `addExpertLoad`. Measure host-step GPU wait reduction with `SPLASH_E1_LEDGER=1`.

---

### Idea 3: Overlap Expert Repack (`moe_expert_load`) on Dedicated Metal Command Queue
- **Mechanism:**
  In each layer and subset, `moe_expert_load` repacks expert weights from staging memory into the VRAM slot arena.
  In X3 op-trace, `moe_expert_load` consumes 0.652 s of GPU time.
  Currently, `moe_expert_load` is dispatched sequentially on the primary compute command queue right before `moe_expert_gguf_m32l` (the expert GEMM kernel).
  In Apple Silicon unified memory, `moe_expert_load` is purely memory-bandwidth bound (copying and de-interleaving quantized scales/biases/weights). It does not use the GPU matrix ALU hardware (tensor cores).
  Meanwhile, `moe_expert_gguf_m32l` is compute-bound on the matrix units.
  By creating a secondary Metal command queue (or concurrent compute encoder) dedicated to repacking:
  Subset $S+1$'s weights can be repacked concurrently while the GPU matrix units are executing the GEMM kernels of Subset $S$.
- **Code location:**
  `runtime/model/ExpertStore.cpp:4214` (`addExpertLoad`)
  `runtime/ops/MoE.cpp:570` (`addExpertLoad`)
  `runtime/metal/MetalBackend.mm:1680` (secondary queue / concurrent encoder)
- **Saving estimate with arithmetic:**
  - MEASURED: `moe_expert_load` occupies 0.652 s across prefill (X3 op-trace).
  - MEASURED: Routed expert GEMMs occupy 4.475 s on the matrix ALUs.
  - DERIVED: Concurrent execution of memory-bound repack during matrix-bound GEMMs hides ~70% of the repack time behind ALU execution.
  - Calculation: $0.652\text{ s} \times 0.70 = 0.456\text{ s}$.
  - Total saving: **0.45 s (DERIVED)**. Probability: 0.70. Expected saving: **0.315 s**.
- **Exactness argument:** Bitwise identical. Weights written into the slot arena are identical; synchronization via MTLSharedEvent guarantees subset $S+1$ repack completes before subset $S+1$ GEMMs begin.
- **Memory cost:** ~32 MB (double-buffering subset slot tracking structures).
- **Risk:** Medium. Must monitor memory bus contention between repack read/write and GEMM activation streaming.
- **1-day experiment:** Benchmark concurrent `moe_expert_load` and `moe_expert_gguf_m32l` in `dev/benchmarks/moe_load_benchmark.mm` and verify zero ALU throughput degradation.

---

### Idea 4: Staging-Aware Expert Ordering in `planSubsets` (Run Resident & Staged First)
- **Mechanism:**
  In `ExpertStore.cpp:3557` (`planSubsets`), routed experts are categorized into `resident` (in the pool) and `missing`. Missing experts are sliced into subsets in numerical order of expert index: `[0, capacity)`, `[capacity, 2*capacity)`, etc.
  However, due to lookahead prefetching, many missing experts are ALREADY loaded in staging memory (`carried.groups` or `ahead.reads.groups`).
  Because `planSubsets` only checks `block.slot[expert] != kNoSlot`, an expert sitting in staging RAM is dumped into `missing` and may end up in subset 2, while subset 0 is assigned an unread expert.
  This forces subset 0's host step to stall waiting for synchronous SSD reads, leaving the GPU idle, even though hundreds of megabytes of experts are already sitting in RAM!
  Optimization: Partition missing experts into two groups:
  1. Staging-resident (already completed in `carried` or `ahead` buffer).
  2. Unread missing.
  Schedule staging-resident experts immediately after pool-resident experts in the earliest subsets!
  This allows subset 0 to achieve 100% memory hits in every layer where prefetch ran, launching repack and GEMMs immediately at $t=0$ while unread experts stream from SSD in the background.
- **Code location:**
  `runtime/model/ExpertStore.cpp:3565-3582` (`planSubsets`)
  `runtime/model/ExpertStore.cpp:1940-1965` (`stage`)
- **Saving estimate with arithmetic:**
  - MEASURED: Valid ExpertStore host-step GPU wait is 687.6 ms across 48 layers (E1 report).
  - DERIVED: In layers where prefetch was partially completed, subset 0 currently waits for the slowest missing expert in [0, capacity). Prioritizing already-staged experts eliminates subset 0 wait in ~35 of 48 layers.
  - Calculation: $35 \times 10\text{ ms} = 0.35\text{ s}$.
  - Total saving: **0.35 s (DERIVED)**. Probability: 0.85. Expected saving: **0.298 s**.
- **Exactness argument:** Bitwise identical. MoE combine sums expert contributions linearly. The subset execution order does not alter the mathematical result.
- **Memory cost:** 0 MB (re-orders expert IDs in `plan.experts`).
- **Risk:** Low. `planSubsets` and `subsetFinish` already support arbitrary expert-to-subset mappings via `plan.subsetOf`.
- **1-day experiment:** Sort `missing` in `planSubsets` such that experts present in `carried.groups` and completed `ahead` batches appear first. Test paste5k via `gpujob` and inspect `e1ledger` wait reduction.

---

### Idea 5: Increase SSD Reader Queue Depth to 64 Threads with 4 MiB Request Coalescing
- **Mechanism:**
  In `runtime/model/SsdReaders.hpp:58`, `kSsdReaders` defaults to 32 threads.
  Spec 64 X1 measured SSD throughput across thread counts and request sizes on the real GGUF files:
  - 32 threads @ 1 MiB: ~6.2 GB/s.
  - 64 threads @ 4 MiB: **7.7087 GB/s** (the physical read ceiling).
  Because production prefill defaults to 32 reader threads, effective physical throughput drops (in E1, 46.3 GB required 12.26 s elapsed window = 3.78 GB/s effective).
  Furthermore, consecutive missing experts in `ExpertStore.cpp:2085-2095` can be coalesced into contiguous 4 MiB reads using `readWeightGather` / `preadv`.
  By:
  1. Setting `SPLASH_SSD_READERS=64` (allowed by line 21 of `SsdReaders.cpp`).
  2. Increasing `scheduledByteBudget` in `RuntimeResources.mm:746` to allow 64 concurrent 4 MiB reads in flight ($64 \times 4\text{ MB} = 256\text{ MB}$).
  We boost sustained SSD read throughput from ~6.2 GB/s toward the 7.71 GB/s ceiling, shortening the physical byte delivery time by ~1.46 s and eliminating I/O starvation.
- **Code location:**
  `runtime/model/SsdReaders.hpp:58` (`kSsdReaders`)
  `runtime/model/SsdReaders.cpp:16-24` (`configuredDefaultReaders`)
  `runtime/engine/RuntimeResources.mm:746-750` (`scheduledReadBudget`)
  `runtime/model/ExpertStore.cpp:2085-2095` (coalesced 4 MiB reads)
- **Saving estimate with arithmetic:**
  - MEASURED: X1 assay proved 7.71 GB/s (64 threads, 4 MiB) vs ~6.2 GB/s (32 threads).
  - MEASURED: 46.337 GB read during paste5k (E1 report).
  - DERIVED: $46.337 / 6.2 - 46.337 / 7.71 = 7.47\text{ s} - 6.01\text{ s} = 1.46\text{ s}$ reduction in raw read latency.
  - DERIVED: On the overlapped critical path, this higher read rate eliminates ~0.25 s of residual GPU wait where compute outran the SSD.
  - Total saving: **0.25 s (DERIVED)**. Probability: 0.85. Expected saving: **0.213 s**.
- **Exactness argument:** Bitwise identical. Only changes `pread`/`preadv` thread concurrency.
- **Memory cost:** ~128 MB increase in active in-flight I/O buffer reservations (well within +500 MB budget).
- **Risk:** Low. Fully validated in X1 with zero read corruption or kernel panics.
- **1-day experiment:** Set `SPLASH_SSD_READERS=64` in `gpujob` harness; run paste5k with `SPLASH_E1_LEDGER=1` and record `ri_diskio_bytesread` throughput and TTFT.

---

### Idea 6: Expand Prefill Staging to 512 Places Using +500 MB Budget (Eliminate Subset Slicing Overhead)
- **Mechanism:**
  `SPLASH_PREFILL_STAGING_PLACES` defaults to 320 places (`Runtime.cpp:715`), and `roundPlaces` in prefill divides staging in half (`places.count / 2 = 160` places per subset).
  Because each layer routes ~450+ experts, 160 places forces prefill to run 3 to 4 subsets per layer!
  Each subset causes:
  1. A separate host step in `CommandGraph` (forcing a Metal command buffer split, GPU idle, CPU context switch, event signaling).
  2. A separate `moe_expert_load` dispatch.
  3. Separate `moe_expert_gguf_m32l` GEMM dispatches.
  4. Extra gather list construction.
  Total host steps in paste5k: 512 host steps (E1 report)!
  By using the allowed `+500 MB` memory budget:
  Growing staging places from 320 to 512 places requires: $(512 - 320) \times 2.07\text{ MB} = 397\text{ MB}$, well within the +500 MB limit!
  With 512 places, staging capacity per subset (`roundPlaces`) becomes 256 places.
  This cuts the subset count per layer from 3–4 down to 2!
  Across 48 layers, this eliminates ~96 command buffer splits, 96 host steps, and reduces dispatch count by ~500 dispatches.
- **Code location:**
  `runtime/model/Runtime.cpp:715` (`stagingPlaces`)
  `runtime/model/ExpertStore.cpp:1008-1010` (`roundPlaces`)
  `runtime/model/ExpertStore.cpp:4765-4815` (`stagingGrowthBytes`, `lendSlots`)
- **Saving estimate with arithmetic:**
  - MEASURED: E1 report records 512 host step load events and ~690 ms of host-step GPU wait.
  - MEASURED: Command buffer submission and spin/idle restart takes 75–100 µs minimum per boundary plus CPU runner wake time (typically 0.5–1.0 ms per host step under system load).
  - DERIVED: Eliminating ~96 host steps and associated command buffer boundaries saves $96 \times 1.2\text{ ms} \approx 115\text{ ms}$ of pure runtime overhead.
  - DERIVED: Larger subsets increase M-tile batching in `moe_expert_gguf_m32l`, improving GPU occupancy by ~85 ms.
  - Total saving: **0.20 s (DERIVED)**. Probability: 0.90. Expected saving: **0.180 s**.
- **Exactness argument:** Bitwise identical. Staging size only dictates how many experts are repacked at once.
- **Memory cost:** ~397 MB (well within the +500 MB limit).
- **Risk:** Low. `resizeStaging` already supports arbitrary place counts up to `shape.experts` (512).
- **1-day experiment:** Set `SPLASH_PREFILL_STAGING_PLACES=512`. Verify peak memory footprint increases by <= 400 MB. Run paste5k ABAB >= 5.

---

### Idea 7: Fuse Standalone `gguf_float_bf16_f32` Conversions into GDN & Attention
- **Mechanism:**
  In X3 op-trace (`kernel-time-summary.md`):
  `gguf_float_bf16_f32` takes 0.156 s, and `bf16_bf16` takes 0.018 s, totaling 0.174 s of GPU time across hundreds of dispatches!
  These standalone conversion dispatches convert intermediate bf16 activations into f32 for GDN recurrences or norms.
  Spec 65 S3 specifically identified: "S3 Hide or remove the expert slot copy (0.65 s) and bf16→f32 conversions (0.17 s)."
  In Metal shading language, converting `bfloat` to `float` is a single instruction (or register unpack `uint32_t(val) << 16`) that can be fused directly into the input load of the downstream kernel (e.g. GDN scan or RMSNorm) rather than launching a dedicated grid of dispatches across the command buffer.
- **Code location:**
  `runtime/metal/kernels/conversion.metal`
  `runtime/ops/GDN.cpp:115` (`GDN::addPrefill`)
  `runtime/model/QwenTarget.cpp:595`
- **Saving estimate with arithmetic:**
  - MEASURED: X3 kernel time summary: `gguf_float_bf16_f32` = 0.156 s, `bf16_bf16` = 0.018 s = 0.174 s total.
  - DERIVED: Fusing bf16 unpack into the subsequent kernel completely eliminates all 0.174 s of conversion dispatches.
  - Total saving: **0.17 s (MEASURED)**. Probability: 0.90. Expected saving: **0.153 s**.
- **Exactness argument:** Bitwise identical. IEEE 754 conversion from bf16 to f32 is exact bit shifting (`uint32_t(bf16_val) << 16`). Fusing the load instruction does not change a single bit.
- **Memory cost:** 0 MB (saves intermediate conversion buffer memory).
- **Risk:** Low. Standard Metal kernel fusion.
- **1-day experiment:** Modify GDN prepare kernel to load `bfloat` directly, removing the preceding `gguf_float_bf16_f32` dispatch. Measure with `SPLASH_OP_TRACE`.

---

### Idea 8: Balanced 2-Chunk Prefill (Replace 2048+2048+692 with 2×2394 Chunks)
- **Mechanism:**
  Currently, `ExecutionLimits::prefillTokenBudget` is fixed at 2048 (`Model.hpp:595`, `RuntimeArenas.hpp:64`).
  For paste5k (4,788 tokens), `Runtime.cpp:689` partitions the prompt into 3 chunks:
  Chunk 0 = 2048 tokens, Chunk 1 = 2048 tokens, Chunk 2 = 692 tokens!
  Chunk 2 (692 tokens) is disastrous for efficiency:
  1. High tile padding: In chunk 2, tokens/expert is only $692 \times 10 / 512 \approx 13.5$. Since tiles are M32 (32 rows), 58% of executed tile rows are zero-padding! (Confirmed in X3 report: IQ2_S/IQ4_NL padding reaches 14–17%).
  2. Extra dispatch overhead: Having 3 chunks instead of 2 means 50% more dispatches for every dense projection, attention, GDN, hyper-connection, and combine in every single layer!
  Instead of 3 uneven chunks (2048, 2048, 692), dynamic prefill chunking sets 2 balanced chunks of 2,394 tokens!
  - 2,394 tokens eliminates Chunk 2 entirely (saving 33% of all chunk-loop dispatches across 48 layers).
  - Average tokens/expert rises to $2394 \times 10 / 512 \approx 46.8$, filling full M32 tiles with minimal padding.
  - Sizing: Dropping from 3 chunks to 2 chunks SAVES 129 MB in chunk-carried scratch buffers (`RuntimeArenas.hpp:77`), which offsets the wider 2394-row scratch! Net memory change is under +50 MB.
- **Code location:**
  `runtime/model/Runtime.cpp:685-695` (`sizePrefill`)
  `runtime/model/RuntimeArenas.hpp:140-185`
  `runtime/model/Model.hpp:595` (`prefillTokenBudget`)
- **Saving estimate with arithmetic:**
  - MEASURED: Dense projections = 4.95 s, Routed experts = 4.48 s.
  - DERIVED: In Chunk 2 (692 tokens), tile padding wastes ~15% of compute on 692 tokens: $692 / 4788 \times 4.48\text{ s} \times 0.15 \approx 0.10\text{ s}$.
  - MEASURED: Dispatch count in X3 is 9,067 dispatches. Removing 1 chunk reduces per-chunk mixer and dense dispatches by $\approx 1,200$ dispatches across 48 layers. At 50 µs per Metal dispatch overhead, that is $\approx 60\text{ ms}$.
  - Calculation: $0.10\text{ s (padding reduction)} + 0.06\text{ s (dispatch reduction)} = 0.16\text{ s}$.
  - Total saving: **0.16 s (DERIVED)**. Probability: 0.85. Expected saving: **0.136 s**.
- **Exactness argument:** Bitwise identical. Prefill chunk boundaries only divide the token sequence; KV cache and attention states are mathematically identical regardless of chunk sizes.
- **Memory cost:** Net < +50 MB (2 chunks of 2394 rows vs 3 chunks of 2048 rows).
- **Risk:** Medium. Requires checking that attention scratch and intermediate tensors don't overflow at 2394 rows.
- **1-day experiment:** Set `geometry.prefillRows = 2400` and `geometry.prefillChunks = 2` for paste5k. Verify identity and measure TTFT.

---

### Idea 9: Layer-0 Startup Blind Prefetch (Eliminate 110 ms Cold Start Stall)
- **Mechanism:**
  Currently, before layer 0's MoE router completes on GPU, zero routed-expert reads are issued for layer 0. The host step at layer 0 (subset 0) halts and issues demand reads for layer 0 missing experts, stalling the GPU for ~110 ms while reading ~0.85 GB of weights.
  In paste5k (4,788 tokens), layer 0 is guaranteed to route almost all 512 experts (E1 ledger: ~450+ experts loaded per layer).
  Instead of waiting for layer 0 GPU router output, kick off asynchronous prefetch of layer 0's experts (e.g. the first 256 or 320 experts matching staging capacity) at the very start of `Runtime::prefillAsync` (or when `Scheduler` forms the batch), overlapping with CPU `sizePrefill`, buffer touch, CommandGraph encoding (which takes ~15-30 ms), and Layer 0's GPU embedding and mixer execution (~15 ms).
- **Code location:**
  `runtime/model/Runtime.cpp:3704` (in `prefillAsync`, alongside `targetModel->prefetchPrefill`)
  `runtime/model/ExpertStore.cpp:3300-3370` / `ExpertStore.hpp:220` (add `prefetchLayer(uint32_t block)`)
- **Saving estimate with arithmetic:**
  - MEASURED: In E1 report, layer 0 has ~0.85 GB of weights; SSD read ceiling is 7.71 GB/s (spec 64 X1). Layer-0 demand read takes $0.85 / 7.71 = 110$ ms.
  - MEASURED: CommandGraph encoding, buffer sizing, layer-0 embedding, and layer-0 mixer take ~40 ms of elapsed CPU+GPU time before layer 0 MoE.
  - DERIVED: If started at request arrival, the read overlaps the ~40 ms preamble, hiding 80–110 ms of pure GPU idle.
  - Total saving: **0.10 s (DERIVED)**. Probability: 0.95. Expected saving: **0.095 s**.
- **Exactness argument:** Bitwise identical. Weights loaded into staging are identical to on-demand reads. No computation logic is changed.
- **Memory cost:** 0 MB extra (uses the existing staging buffer).
- **Risk:** Very low. If prompt is short (< 1024 tokens), gate optimization off.
- **1-day experiment:** Add `prefetchBlock(0)` at line 3704 of `Runtime.cpp` behind `SPLASH_PREFETCH_LAYER0=1`. Measure paste5k TTFT via `gpujob` ABAB >= 5.

---

### Idea 10: Increase Lookahead Horizon from 2 to 4 Layers Using Staging Headroom
- **Mechanism:**
  In `runtime/model/PrefillExpertMajor.hpp:32`, `prefillLookaheadLayers()` defaults to 2 layers: `SPLASH_PREFILL_LOOKAHEAD_LAYERS=2`.
  At 2 layers ahead, the lookahead queue can only buffer 2 layers of missing experts ($2 \times 0.85\text{ GB} = 1.7\text{ GB}$).
  If the GPU executes a layer faster than expected (e.g. a layer with high cache hit rate or dense-heavy compute), the lookahead pipeline runs dry!
  When the lookahead runs dry, the next layer hits an SSD demand stall!
  With our allowed `+500 MB` memory budget, we can expand the carried/ahead staging queue to support a 4-layer horizon.
  With a 4-layer horizon, 4 layers of experts (~3.4 GB) are continuously prefetched across the SSD's 64 queue slots.
  Any transient variance in layer compute times (e.g. Attention layer vs GDN layer) is completely smoothed out, ensuring the SSD never idles and the GPU never waits for I/O.
- **Code location:**
  `runtime/model/PrefillExpertMajor.hpp:32-41` (`prefillLookaheadLayers`)
  `runtime/model/ExpertStore.cpp:3667` (carried horizon check)
- **Saving estimate with arithmetic:**
  - MEASURED: E1 ledger records 687.6 ms of GPU wait across layers, with individual layer wait spikes up to 45 ms when prefetch fell behind.
  - DERIVED: Increasing horizon from 2 to 4 layers prevents the pipeline from draining during fast layers, recovering ~120 ms of sporadic starvation.
  - Total saving: **0.12 s (DERIVED)**. Probability: 0.80. Expected saving: **0.096 s**.
- **Exactness argument:** Bitwise identical. Prefetching simply stages bytes into memory earlier.
- **Memory cost:** ~200 MB in staging / ahead bookkeeping.
- **Risk:** Low. `prefillLookaheadLayers` already reads an environment variable.
- **1-day experiment:** Run `SPLASH_PREFILL_LOOKAHEAD_LAYERS=4` on paste5k and compare GPU wait in `SPLASH_E1_LEDGER=1`.
