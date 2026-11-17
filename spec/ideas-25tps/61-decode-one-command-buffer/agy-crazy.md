# Crazy & Unconventional Speedup Ideas for Cold Prefill and Decode

## 1. Ten Crazy Ideas & Ruthless Self-Checks

### Idea 1 (Decode): Monolithic Decode Graph with In-GPU `MTLSharedEvent` Wait
Replace the 49 segmented `MTLCommandBuffer` dispatches per cycle (`ExpertStore.cpp:4058-4085`, `MetalBackend.mm:582-635`) with a single monolithic pre-encoded command buffer. Hardware waits via `[encoder encodeWaitForEvent:value:]` before each layer's MoE repack/GEMM, signaled directly by the SSD reader thread when demand blocks land.
- **Rule check**: 100% exact (same kernels, inputs, weights). Memory: 0 delta.
- **Physics**: Eliminates GPU pickup idle (1.82 ms [MEASURED]) and signal idle (1.66 ms [MEASURED]), overlaps host planning (10.78 ms [MEASURED]), and cuts inter-cycle gap (2.28 ms [MEASURED]). Expected saving: **-9.5 to -11.5 ms/cycle** (123.4 -> 112.9 ms, 15.2 -> 16.7 tok/s) [DERIVED].
- **Closest dead idea**: `wt-60-fb` Ideas 4 & 5. Differs by replacing host-deferred CPU segmentation with GPU hardware event synchronization. **SURVIVES.**

### Idea 2 (Prefill): Cold Prefill Chunk Doubling to $M=4096$ (+500 MB Budget)
Cold prefill slices 4,699 tokens into 3 chunks ($M=2048, 2048, 603$), paying 144 layer transitions, pipeline flushes, and tail padding across 48 layers. Spend +180 MB of the +500 MB prefill allowance to double chunk size to $M=4096$, executing in two chunks ($4096 + 603$) or a single 4,699-token chunk.
- **Rule check**: 100% exact (chunk size is an arbitrary engine partition). Memory: +180 MB peak activation scratch [DERIVED] (within +500 MB).
- **Physics**: Eliminates 48 layer flushes and cuts tail padding. Expected saving: **-120 to -180 ms TTFT** [DERIVED/GUESS].
- **Closest dead idea**: `r60/plan.md` P2 (cross-chunk merged tiles). Differs by enlarging physical execution geometry. **SURVIVES.**

### Idea 3 (Decode): Lock-Free Direct NVMe Queue Saturation for `SsdReaders`
`SsdReaders.cpp:215-240` serializes task submission through two `std::set` red-black tree allocations and a shared `std::mutex`, delivering only 2.96 GB/s while busy [MEASURED] vs 4.53 GB/s QD4 sweep [MEASURED]. Replace `SsdReaders` queue with a lock-free submission ring pinned at QD8 during demand windows.
- **Rule check**: 100% exact (same bytes into same staging spans). Memory: 0 delta.
- **Physics**: 179.1 MB demand at 4.53 GB/s takes 39.5 ms vs 65.8 ms read window [MEASURED]. Closing half the gap saves **-10 to -13 ms/cycle** [DERIVED].
- **Closest dead idea**: `wt-60-fb` T3. Differs by eliminating mutex/queue submission bottlenecks rather than throttling read-ahead. **SURVIVES.**

### Idea 4 (Prefill): Layer 0 Position-Independent Token Deduplication
In paste5k (4,699 tokens), there are only 1,025 unique token IDs (4.6x duplication factor [MEASURED `r48/j:126`]). Before Layer 0 GDN recurrence, embeddings, `mixerHyper`, and `gdn.inputProjection` ($N=16512, K=2560$) are pure pointwise functions of token ID. Evaluate them once per unique token and scatter.
- **Rule check**: 100% exact (identical inputs to IEEE 754 kernels produce identical outputs). Memory: +34 MB temporary scratch [DERIVED] (within +500 MB).
- **Physics**: Eliminates 318.1 GFLOPs of GEMM compute at 7.46 TFLOPS [MEASURED]. Expected saving: **-42 ms TTFT** [DERIVED].
- **Closest dead idea**: `r48/j` Idea 7. Parked in r48, never implemented. **SURVIVES.**

### Idea 5 (Decode): Lossless Non-Expert BF16 Exponent Packing to Fund +190 Expert Slots
Non-expert resident weights take 1.528 GB RAM [MEASURED `tried-ledger.md:88`]. Exponents span only 43 values (top 32 cover 100%). Packing exponents into 5-bit codes (13 bits/weight) losslessly compresses non-expert weights by 380 MB, funding 190 additional expert slots in the cache arena.
- **Rule check**: 100% exact (lossless entropy encoding; bit-identical expansion). Memory: 0 delta (reallocated within budget).
- **Physics**: +190 slots (+4.5% capacity) raises hit rate by ~1.0 pt [DERIVED], cutting ~8 MB demand reads = **-2.5 ms/cycle** [DERIVED].
- **Closest dead idea**: `tried-ledger.md:90`. Measured offline, never integrated into engine loader. **SURVIVES.**

### Idea 6 (Prefill): Dual Metal Command Queue Concurrency for GDN Scan & GEMMs
In GDN layers, once `inputProjection` completes, the GDN recurrent scan ($h_t = \alpha h_{t-1} + k_t v_t^\top$, 413 ms [MEASURED]) runs sequentially on Queue 1, while independent router GEMM (171 ms) and shared-expert GEMM (190 ms) run concurrently on Queue 2, overlapping memory and ALU compute.
- **Rule check**: 100% exact (disjoint buffers, identical kernels). Memory: 0 delta.
- **Physics**: Overlaps ~1.6 ms GEMM per GDN layer $\times 36 = \mathbf{-57.6\text{ ms TTFT}}$ (verified 31.7% overlap in `r60/plan.md:58-60`).
- **Closest dead idea**: `r60/plan.md` Rank 3. Verified in microbench, never integrated into prefill graph. **SURVIVES.**

### Idea 7 (Decode): Zero-Copy Page-Aligned SSD Direct DMA to Metal Staging
Allocate decode staging buffers on 16 KiB page boundaries as `MTLResourceStorageModeShared` and issue `pread` directly with `F_NOCACHE`, having the NVMe controller DMA straight into GPU-accessible unified memory with zero kernel intermediate copies and no host cache pollution.
- **Rule check**: 100% exact. Memory: 0 delta.
- **Physics**: Eliminates CPU LPDDR5 cache bounce across 179 MB/cycle. Expected saving: **-1.5 to -2.0 ms/cycle** [DERIVED/GUESS].
- **Closest dead idea**: `r48/j` Idea 6 (prefill native loading). Differs by targeting decode staging directly. **SURVIVES.**

### Idea 8 (Decode): Speculative Verify Row Early-Divergence Pruning
Mask out candidate token 2's MoE expert streaming across layers 10..47 if candidate token 1's intermediate hidden state diverges from the prompt trajectory.
- **Rule check**: **FAILS RULE 1 (Exactness)**. Target logits exist only after Layer 47 final norm; early divergence is heuristic. **DEAD.**
- **Closest dead idea**: `tried-ledger.md:66` (mid-pass row truncation).

### Idea 9 (Prefill): Associative Chunked Flash-Linear-Attention for GDN Scan
Reformulate GDN recurrent scan ($h_t = \alpha h_{t-1} + k_t v_t^\top$) into chunked matrix multiplies $(Q K^\top \odot D) V$ to eliminate sequential scan.
- **Rule check**: **FAILS RULE 1 (Exactness)**. Floating-point associative reordering ($(A+B)+C \ne A+(B+C)$) changes LSBs and breaks bitwise exactness. **DEAD.**
- **Closest dead idea**: `r48/n` Idea 5.

### Idea 10 (Prefill): CPU SME2/NEON Asynchronous Sparse Block Indexer Offload
Offload the 368 ms GPU Sparse Block Indexer (`score` 342 ms, `select` 24 ms [MEASURED `r60/plan.md:19`]) to CPU P-cores (SME2/NEON @ 2.4 TFLOPS).
- **Rule check**: **FAILS PHYSICS (Data Hazard)**. Attention runs *before* MoE in layer $L$, and Layer $L$ indexer queries depend on Layer $L-1$ MoE output. CPU execution cannot overlap with MoE of the same or preceding layer without blocking the GPU. **DEAD.**
- **Closest dead idea**: `r48/n` Idea 6.

---

## 2. Best Surviving Idea: Monolithic Decode Graph with Hardware Event Wait

### Concrete Implementation Sketch
- **Files & Functions**:
  - `runtime/metal/MetalBackend.mm:582-635`: In `encodeStepWait()`, replace `step.before`/`step.after` command buffer splitting with `[encoder encodeWaitForEvent:step.event value:step.sequence]` and `[encoder encodeSignalEvent:step.event value:step.nextSequence]`.
  - `runtime/model/ExpertStore.cpp:4058-4085`: In `load()`, eliminate `graph.hostDeferred` and `graph.resume()`. Pre-record all 48 layer dispatches into one command buffer during `addVerify` (`QwenTarget.cpp:551-572`).
  - `runtime/model/SsdReaders.cpp:640-660`: In `finishScheduled()`, signal the layer's `MTLSharedEvent` immediately when a block's demand tasks complete: `[step.event setSignaledValue:step.sequence]`.
- **Expected Saving**: **-9.5 to -11.5 ms/cycle** (123.4 -> ~112.5 ms, **15.2 -> 16.8 tok/s**, +10.5% tg/s) [DERIVED].
- **Exactness Test**: Run 128 decode tokens with identical greedy sampling seed; assert 0 logit diffs and bitwise token match against baseline.
- **Sabotage Test**: Intentionally omit signaling the `MTLSharedEvent` on Layer 2; verify command watchdog times out and detects the hang.
- **Smallest First Experiment (≤ 1 day)**: In a microbench, chain 48 small dispatches separated by `MTLSharedEvent` waits signaled by a background timer thread vs 48 separate `MTLCommandBuffer` submissions; measure elapsed GPU idle bubbles.
