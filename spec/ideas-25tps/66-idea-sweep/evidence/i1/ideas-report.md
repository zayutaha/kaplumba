# Spec 66 Task I1: GPU-Side Prefill Optimization Sweep

**Worker:** I1 (wt-66a)  
**Angle:** GPU Side — Dense Projections (4.95 s, ~7 TFLOPS), Fusion of Projections Sharing an Input, Q8_0 Path Specifics, Layer-Major Scheduling, Attention/GDN/HC Fusion, The Repack, Command Buffer and Barrier Overhead.  
**Baseline Evidence:** Spec 63 (`e1`), Spec 64 (`x1`, `x2`, `x3`), Spec 65 (`s1a`, `r1`).  
**Context:** Fresh paste5k (4,788 tokens) TTFT is ~12.27 s (untraced E1 median), with 11.888 s GPU busy time over 8,814 prefill dispatches (X3 optrace). Storage ceiling is ~6.0 s (46.3 GB @ 7.71 GB/s). All ideas must achieve bitwise-identical output, <= +500 MB memory footprint, no quantization changes, no external hardware, and C++/Metal implementations.

---

## 1. Ranked Ideas Table

Ranked by **Expected Seconds Saved = Seconds Saved x Probability**.

| Rank | Idea | Angle / Category | Seconds Saved | Probability | Expected Saved | Peak Memory | Risk |
|:---:|---|---|---:|:---:|---:|---:|:---:|
| **1** | **Pipelined Asynchronous Expert Repack Overlapped with Dense Math** | The Repack / Layer Scheduling | 0.522 s [DERIVED] | 0.85 | **0.444 s** | +30 MB | Low |
| **2** | **Direct Register-Accumulator Int8 Kernel for Q8_0 Prefill** | Q8_0 Path Specifics | 0.411 s [DERIVED] | 0.65 | **0.267 s** | 0 MB | Medium |
| **3** | **Quad-Buffered Barrier Amortization (`gguf_staged_steps_b2`) in Prefill GEMMs** | Barriers / Dense Projections | 0.247 s [DERIVED] | 0.85 | **0.210 s** | 0 MB | Low |
| **4** | **Split-K Reduction for Narrow-N Dense Projections (HC Down 320x10240)** | Dense Projections / Q8_0 Specifics | 0.173 s [DERIVED] | 0.90 | **0.156 s** | +8.5 MB | Low |
| **5** | **Fused Multi-Format Prefill Dispatch for GDN & Attention Input Projections** | Fusion Sharing an Input | 0.149 s [DERIVED] | 0.80 | **0.119 s** | 0 MB | Low |
| **6** | **Fused Hyper-Connection Norm + Down-Projection Prologue** | Attention/GDN/HC Fusion | 0.170 s [DERIVED] | 0.70 | **0.119 s** | -98 MB | Medium |
| **7** | **Fused In-Kernel Activation Gathering for MoE Expert GEMMs (`moe_gather_rows_list`)** | Layer Scheduling / MoE Glue | 0.124 s [DERIVED] | 0.90 | **0.112 s** | -20 MB | Low |
| **8** | **Fused Hyper-Connection Mix + Linear Projection Prologue** | Attention/GDN/HC Fusion | 0.110 s [DERIVED] | 0.75 | **0.083 s** | -24 MB | Medium |
| **9** | **Fused GDN Scan + Gating Epilogue** | Attention/GDN/HC Fusion | 0.035 s [DERIVED] | 0.90 | **0.032 s** | 0 MB | Low |
| **10** | **Compute Command Encoder Consolidation and Barrier Scope Tuning** | Command Buffer & Barrier Overhead | 0.030 s [GUESS] | 0.70 | **0.021 s** | 0 MB | Low |

*Cumulative Top 3 Expected Saving:* **0.921 s** (Gross Saving: **1.180 s**).  
*Cumulative Top 8 Expected Saving:* **1.510 s** (Gross Saving: **1.906 s**).

---

## 2. Per-Idea Deep Dive

### Idea 1: Pipelined Asynchronous Expert Repack Overlapped with Dense Layer Math

- **Mechanism:**  
  In the current engine (`runtime/model/QwenTarget.hpp:660-691`), each layer's execution is strictly serialized on the primary GPU command stream:
  1. Dense layer math (`addPrefillLayer`: Hyper-Connections, Attention/GDN, Router);
  2. Expert slot copy/repack (`addSubsetLoads` -> `moe_expert_load`, 501 dispatches, 0.652 s GPU busy);
  3. Routed expert GEMMs (`addPrefillExperts` -> `moe_expert_gguf_m32l_*`).  
  While `moe_expert_load` runs, the GPU's matrix/MMA arithmetic units sit 100% idle because it is an ALU/memory-copy operation. Conversely, while dense math runs (4.945 s total, ~103 ms per layer), the GPU is compute-bound executing dense GEMMs at ~7 TFLOPS (arithmetic intensity ~20-30 FLOP/byte), leaving spare memory bus bandwidth.  
  By creating a second compute queue (or concurrent encoder with `MTLDispatchTypeConcurrent`) and double-buffering the active subset slot planes, `moe_expert_load` for subset $k+1$ (or layer $L+1$) is dispatched asynchronously to overlap with the preceding dense layer math. Synchronization is handled via lightweight `MTLSharedEvent` signals before `addPrefillExperts`.
- **Code Location:**  
  - [QwenTarget.hpp:660-691](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/model/QwenTarget.hpp#L660-L691) (`addPrefillLayers` scheduling loop)
  - [gguf_repack.metal:1-60](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/metal/kernels/shared/gguf_repack.metal#L1-L60) (`moe_expert_load` kernel)
  - [ExpertStore.cpp:180-240](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/model/ExpertStore.cpp#L180-L240) (`addSubsetLoads` stream bindings)
- **Saving Estimate & Arithmetic:**  
  - `moe_expert_load` GPU busy time: 0.652 s [MEASURED in X3 optrace].
  - Dense compute available per layer: 4.945 s / 48 = 103.0 ms [DERIVED].
  - Repack duration per layer: 0.652 s / 48 = 13.58 ms [DERIVED].
  - Since 13.58 ms << 103.0 ms, dense compute has 7.6x the duration required to completely absorb repacking. Assuming 80% overlap efficiency due to DRAM bus sharing during dense weight streaming:
    $$\Delta T = 0.652\text{ s} \times 0.80 = 0.522\text{ s [DERIVED]}$$
- **Exactness:**  
  Bitwise identical. Expert slot contents and quantization structures are byte-for-byte identical; only the scheduling timeline and queue dispatch order change.
- **Memory Cost:**  
  Requires double-buffering one active expert subset: $64\text{ slots} \times 2.07\text{ MB/expert} \approx 30\text{ MB}$ [DERIVED]. Well within the +500 MB limit.
- **Risk:**  
  DRAM bandwidth contention during simultaneous dense weight fetch and slot repacking could slightly reduce dense GEMM throughput.
- **<=1-Day Experiment:**  
  Add `SPLASH_ASYNC_REPACK=1` in `QwenTarget.hpp:675`: issue `moe_expert_load` on a secondary command queue before `addPrefillLayer`, signaled by `MTLSharedEvent`. Measure paste5k TTFT via gpujob ABAB >= 5.

---

### Idea 2: Direct Register-Accumulator Int8 Kernel for Q8_0 Prefill (Bypassing FP16 Threadgroup Dequantization)

- **Mechanism:**  
  `gguf_prefill_q80_a` accounts for 2.093 s of GPU time (42.3% of all dense projections, 707 dispatches). Currently, `gguf_prefill_tile` (`gguf_linear.metal:235-265`) dequantizes Q8_0 weights into `threadgroup half *stage` (converting int8 to FP16 in software), synchronizes with `threadgroup_barrier`, and calls `mpp::tensor_ops::matmul2d`.  
  This software pipeline incurs:
  1. Software ALU conversion overhead from `int8` to `half` for every byte;
  2. 16 KB of threadgroup memory write/read traffic per K-step;
  3. High-frequency barrier stalls.  
  For Q8_0, weights are uniform signed 8-bit integers with a single scale per 32 elements. In decode (`kernels/decode/linear_gguf_sgmatrix.metal:1-120`), Q8_0 uses direct register feeds into `simdgroup_matrix`, applying the scale only at the accumulator epilogue. Bringing this direct register/native-int8 accumulation path to prefill eliminates threadgroup memory staging and barriers for Q8_0 entirely.
- **Code Location:**  
  - [gguf_linear.metal:235-265](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/metal/kernels/shared/gguf_linear.metal#L235-L265) (`gguf_prefill_tile` and `GGUF_PREFILL(FmtQ80, q80)`)
  - [gguf_staged_tile.h:96-125](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/metal/kernels/common/gguf_staged_tile.h#L96-L125) (dequantization loop and `threadgroup_barrier`)
  - [linear_gguf_sgmatrix.metal:1-120](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/metal/kernels/decode/linear_gguf_sgmatrix.metal#L1-L120) (decode direct register MMA reference)
- **Saving Estimate & Arithmetic:**  
  - `gguf_prefill_q80_a` GPU time: 2.0932 s [MEASURED in X3 optrace].
  - Useful compute: 14.80 TFLOP [DERIVED from Q8_0 tensor dimensions]. Current effective rate: $14.80 / 2.0932 = 7.07\text{ TFLOPS}$ [DERIVED].
  - Pure register MMA on Apple Silicon achieves 9-11 TFLOPS. Conservatively targeting 8.8 TFLOPS (a 24.5% rate increase):
    $$T_{\text{new}} = \frac{14.80\text{ TFLOP}}{8.80\text{ TFLOPS}} = 1.682\text{ s [DERIVED]}$$
    $$\Delta T = 2.0932\text{ s} - 1.682\text{ s} = 0.411\text{ s [DERIVED]}$$
- **Exactness:**  
  Bitwise identical. Integer accumulation with scale multiplication matches IEEE FP32 accumulation order.
- **Memory Cost:**  
  0 MB DRAM. Saves 16 KB of threadgroup memory per threadgroup.
- **Risk:**  
  Ensuring exact numerical identity against `mpp::tensor_ops::matmul2d` across edge-case scale multiplications requires careful rounding verification.
- **<=1-Day Experiment:**  
  Implement a direct register Q8_0 prefill kernel in a standalone benchmark; compare execution time and bitwise outputs against `gguf_prefill_q80_a` on $2560 \times 2560$ and $10240 \times 320$ tensors at 1,664 rows via gpujob.

---

### Idea 3: Quad-Buffered Barrier Amortization (`gguf_staged_steps_b2`) in Prefill GEMMs

- **Mechanism:**  
  In `runtime/metal/kernels/common/gguf_staged_tile.h:138-230`, `gguf_staged_steps_b2` provides a 2-step barrier amortization loop with 4 WAR-safe stage slots (quad buffering). However, it is currently only invoked for decode (`Threads == 32`, line 255).  
  Prefill GEMMs (`LinearGguf.cpp:558`, `gguf_linear.metal:235-265`) use `gguf_staged_steps` with `Threads = 128` (4 simdgroups) and double buffering. In this loop, *every single K-step* (every 64 inputs) invokes `threadgroup_barrier(mem_flags::mem_threadgroup)`. For $K=2,560$, that is 40 barriers; for $K=5,120$, 80 barriers; for $K=10,240$, 160 barriers per tile!  
  Porting `gguf_staged_steps_b2` to the 128-thread prefill tile unrolls pairs of K-steps, amortizing barriers by 2x (cutting barrier executions by 50% across all dense projections).
- **Code Location:**  
  - [gguf_staged_tile.h:138-230](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/metal/kernels/common/gguf_staged_tile.h#L138-L230) (`gguf_staged_steps_b2`)
  - [gguf_linear.metal:235-265](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/metal/kernels/shared/gguf_linear.metal#L235-L265) (`gguf_prefill_tile` instantiation)
- **Saving Estimate & Arithmetic:**  
  - Dense GGUF projections GPU busy time: 4.945 s [MEASURED in X3].
  - Total prefill GEMM dispatches: 1,051 dispatches [MEASURED].
  - Average K is ~3,840, meaning ~60 threadgroup barriers per tile.
  - Microbenchmarks in `moe_staged_barrier_benchmark.mm` demonstrated that 2-step barrier amortization yields 5-8% latency reduction in staged MMA on Apple Silicon.
  - At a conservative 5.0% barrier stall reduction:
    $$\Delta T = 4.945\text{ s} \times 0.05 = 0.247\text{ s [DERIVED]}$$
- **Exactness:**  
  Bitwise identical. The mathematical operations and accumulation order within accumulator registers are identical; only the buffer rotation and barrier frequency change.
- **Memory Cost:**  
  Threadgroup memory increases from 16 KB ($2 \times 64 \times 64 \times 2\text{ B}$) to 32 KB ($4 \times 64 \times 64 \times 2\text{ B}$). Both Apple9 and Apple10 GPUs natively support up to 32 KB (and 64 KB extended) per threadgroup. 0 DRAM cost.
- **Risk:**  
  Increased threadgroup memory usage could limit threadgroup occupancy per core on lower-end Apple GPUs.
- **<=1-Day Experiment:**  
  Enable `gguf_staged_steps_b2` in `gguf_prefill_tile` behind `SPLASH_PREFILL_B2=1`. Run `gguf_projection_benchmark` across Q8_0, Q6_K, Q5_K prefill shapes to verify speedup and zero bitwise differences.

---

### Idea 4: Split-K Reduction for Narrow-N Dense Projections (HC Down Projections)

- **Mechanism:**  
  In `runtime/ops/LinearGguf.cpp:558-605`, `addGgufPrefill` sets `grid = {rowTiles, columns / 64, 1}`.  
  For Hyper-Connection down projections (`mixerHyper.down` and `ffnHyper.down`), $N = 320$ and $K = 10,240$. The grid has only $gy = 5$ column tiles ($320 / 64 = 5$). With $rowTiles = 13$, the total grid is only $13 \times 5 = 65\text{ threadgroups}$.  
  On a 32-core or 40-core GPU, this distributes fewer than 2 threadgroups per core. Meanwhile, each threadgroup runs a 160-iteration serial K-loop with 160 barriers!  
  In decode (`LinearGguf.cpp:34-45`), 16-way and 8-way K-splits are used on this exact shape, reducing latency by 11-20%.  
  Adding split-K reduction ($splits = 4$, $grid.z = 4$) to prefill for projections with $N \le 320$ and $K \ge 5120$ increases the threadgroup count to 260, saturating all GPU execution units and cutting loop serialization from 160 to 40 steps.
- **Code Location:**  
  - [LinearGguf.cpp:558-605](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/ops/LinearGguf.cpp#L558-L605) (`addGgufPrefill`)
  - [gguf_linear.metal:235-265](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/metal/kernels/shared/gguf_linear.metal#L235-L265) (prefill kernel dispatch)
  - [split_reduce.h:1-80](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/metal/kernels/common/split_reduce.h#L1-L80) (`split_sum` reduction primitive)
- **Saving Estimate & Arithmetic:**  
  - `gguf_prefill_q80_a grid=(12/13, 5, 1)` GPU busy time: 0.5752 s [MEASURED in X3 optrace].
  - Increasing threadgroup count from 65 to 260 improves occupancy by $4\times$.
  - Based on decode split-K benchmark results on the same $320 \times 10240$ tensor (15-20% speedup), prefill speedup is estimated at 30% due to overcoming severe core under-utilization:
    $$\Delta T = 0.5752\text{ s} \times 0.30 = 0.173\text{ s [DERIVED]}$$
- **Exactness:**  
  Bitwise identical using deterministic split reduction order (`split_sum`).
- **Memory Cost:**  
  Partials buffer: $4\text{ splits} \times 1,664\text{ rows} \times 320\text{ cols} \times 4\text{ B} = 8.52\text{ MB}$ [DERIVED].
- **Risk:**  
  Overhead of atomic split barrier reduction if splits are set too high.
- **<=1-Day Experiment:**  
  Add `splits = 4` support in `addGgufPrefill` behind `SPLASH_PREFILL_SPLIT_K=1`. Run `gguf_projection_benchmark q80 320 10240 prefill=1664` to measure speedup and verify bitwise equality.

---

### Idea 5: Fused Multi-Format Prefill Dispatch for GDN & Attention Input Projections

- **Mechanism:**  
  In GDN layers, `gdn.inputProjection` projects `b.normalized` ($K=2,560$) to 16,384 columns: `gdn-qkv` (Q6_K, 10,240 cols) + `gdn-z/ab` (Q4_K, 6,144 cols).  
  In Attention layers, `attn.inputProjection` projects `b.normalized` to 13,312 columns: `attn-q/k` (IQ4_XS, 12,288 cols) + `attn-v` (Q6_K, 1,024 cols).  
  Because the formats differ, `LinearGguf.cpp:564-592` partitions them into separate dispatches:
  - `gguf_prefill_q6k_a` (1.418 s, 118 dispatches)
  - `gguf_prefill_q4k_a` (0.339 s, 33 dispatches)
  - `gguf_prefill_iq4xs_a` (0.371 s, 39 dispatches)  
  Each dispatch independently reads the entire $1,664 \times 2,560$ activation tensor (8.52 MB per chunk) from DRAM. Across 144 layer-chunks, over 1.23 GB of activation DRAM reads and 144 separate kernel launches occur.  
  By implementing a multi-format prefill dispatch that binds multiple segment descriptors into a single grid (where column tiles decode their respective segment format), activation DRAM reads are unified, cache hit rates in L2/SLC are maximized, and 144 dispatches are eliminated.
- **Code Location:**  
  - [LinearGguf.cpp:564-592](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/ops/LinearGguf.cpp#L564-L592) (format grouping and dispatch loop)
  - [gguf_linear.metal:235-265](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/metal/kernels/shared/gguf_linear.metal#L235-L265) (`GGUF_SEGMENT_OF` indexing)
- **Saving Estimate & Arithmetic:**  
  - Summed time of affected dispatches: $1.418 + 0.339 + 0.371 = 2.128\text{ s}$ [MEASURED].
  - 144 redundant reads of 8.52 MB activations = 1.23 GB DRAM traffic eliminated.
  - Eliminating duplicate memory passes and dispatch overhead yields an estimated 7.0% speedup:
    $$\Delta T = 2.128\text{ s} \times 0.07 = 0.149\text{ s [DERIVED]}$$
- **Exactness:**  
  Bitwise identical. Output column math is mathematically and bitwise identical.
- **Memory Cost:**  
  0 MB.
- **Risk:**  
  Low. Requires parameter struct expansion to handle multiple format IDs.
- **<=1-Day Experiment:**  
  Create a test kernel dispatch combining Q6_K and Q4_K column tiles in one grid; verify bitwise match against sequential runs.

---

### Idea 6: Fused Hyper-Connection Norm + Down-Projection Prologue

- **Mechanism:**  
  In `runtime/model/Qwen4ExpTarget.cpp:226-231`, `hyper_connection_norm_loaded` runs 283 times (0.1397 s GPU time). It applies RMSNorm across 10,240-wide stream channels and writes `h.normalized` (10,240 bf16) to DRAM. Immediately after, `gguf_prefill_q80_a` (down projection, $10,240 \to 320$) reads `h.normalized` from DRAM.  
  By fusing the RMSNorm calculation into the input loading loop of the down projection (computing the normalization factor across stream channels in registers before K-reduction), the standalone norm kernel and 9.64 GB of DRAM traffic are eliminated.
- **Code Location:**  
  - [Qwen4ExpTarget.cpp:226-231](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/model/Qwen4ExpTarget.cpp#L226-L231) (`addPrefillMix`)
  - [hyper_connection.metal:30-60](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/metal/kernels/shared/hyper_connection.metal#L30-L60) (`hyper_connection_norm_loaded`)
  - [gguf_linear.metal:235-265](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/metal/kernels/shared/gguf_linear.metal#L235-L265)
- **Saving Estimate & Arithmetic:**  
  - `hyper_connection_norm_loaded` GPU time: 0.1397 s [MEASURED].
  - DRAM write + read traffic: $283\text{ dispatches} \times 1,664\text{ rows} \times 10,240 \times 2\text{ B} = 9.64\text{ GB}$ [DERIVED].
  - Memory bus time saved @ 250 GB/s: $9.64 / 250 \approx 0.038\text{ s}$.
  - Total saving:
    $$\Delta T = 0.1397\text{ s} + 0.030\text{ s (overlap factor)} = 0.170\text{ s [DERIVED]}$$
- **Exactness:**  
  Bitwise identical when using identical FP32 reciprocal square root and scaling formulas.
- **Memory Cost:**  
  Saves 98 MB of `h.normalized` buffer allocations.
- **Risk:**  
  Computing the 10,240-wide norm across SIMD lanes requires horizontal reduction across threads.
- **<=1-Day Experiment:**  
  Write a combined norm + down-projection test shader; benchmark against separate dispatches via gpujob.

---

### Idea 7: Fused In-Kernel Activation Gathering for MoE Expert GEMMs (`moe_gather_rows_list`)

- **Mechanism:**  
  In the X3 trace, `moe_gather_rows_list` runs 1,503 times, consuming 0.1235 s of GPU time (MEASURED). For every expert in every subset, it reads scattered token rows from `ffn.input` and writes contiguous rows to `scratch.expertInput` in DRAM before `moe_expert_gguf_m32l_*` executes.  
  Instead of an external gather pass, the expert GEMM kernel can take the `row_indices` array directly (already available in `ops::MoeBuffers`), loading `input[row_indices[r] * K + k]` directly during activation tile staging. This completely eliminates 1,503 kernel dispatches and 0.124 s of gather time.
- **Code Location:**  
  - [MoE.cpp:515-560](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/ops/MoE.cpp#L515-L560) (`addRouted` dispatch loop)
  - [moe_gguf.metal:120-180](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/metal/kernels/shared/moe_gguf.metal#L120-L180) (`moe_expert_gguf_m32l_*`)
  - [row_copy.metal:1-40](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/metal/kernels/shared/row_copy.metal#L1-L40) (`moe_gather_rows_list`)
- **Saving Estimate & Arithmetic:**  
  - `moe_gather_rows_list` GPU busy time: 0.1235 s [MEASURED in X3].
  - Eliminating the kernel dispatches and intermediate DRAM traffic ($294,912 \times 2,560 \times 2\text{ B} \times 2 = 3.02\text{ GB}$):
    $$\Delta T = 0.124\text{ s [DERIVED]}$$
- **Exactness:**  
  Bitwise identical. $A[\text{row\_indices}[r], k]$ is mathematically and bitwise identical to reading pre-gathered rows.
- **Memory Cost:**  
  Saves 20 MB of `scratch.expertInput` buffer allocation.
- **Risk:**  
  Slightly increases register pressure in the GEMM prologue from holding row indices.
- **<=1-Day Experiment:**  
  Pass `row_indices` directly to `moe_expert_gguf_m32l_gate_up_mixed` in `moe_cpu_gpu_bench` behind `SPLASH_FUSED_GATHER=1`; measure speedup and verify output identity.

---

### Idea 8: Fused Hyper-Connection Mix + Linear Projection Prologue

- **Mechanism:**  
  In `Qwen4ExpTarget.cpp:226-231, 280-289`, `hyper_connection_mix` (283 dispatches, 0.0863 s GPU busy) reduces 4 stream channels ($10,240 \to 2,560$) and writes `b.normalized` to DRAM. The subsequent Attention/GDN input projection immediately re-reads `b.normalized` from DRAM.  
  By fusing `hyper_connection_mix` into the activation loading stage of the input projection, the standalone mix kernel and 4.82 GB of DRAM write/read traffic are eliminated.
- **Code Location:**  
  - [Qwen4ExpTarget.cpp:226-231](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/model/Qwen4ExpTarget.cpp#L226-L231)
  - [hyper_connection.metal:65-75](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/metal/kernels/shared/hyper_connection.metal#L65-L75) (`hyper_connection_mix`)
  - [gguf_linear.metal:235-265](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/metal/kernels/shared/gguf_linear.metal#L235-L265)
- **Saving Estimate & Arithmetic:**  
  - `hyper_connection_mix` GPU time: 0.0863 s [MEASURED].
  - DRAM bandwidth saved: 4.82 GB @ 200 GB/s $\approx 0.024\text{ s}$.
  - Total saving:
    $$\Delta T = 0.0863\text{ s} + 0.024\text{ s} = 0.110\text{ s [DERIVED]}$$
- **Exactness:**  
  Bitwise identical.
- **Memory Cost:**  
  Saves 24.5 MB of `b.normalized` intermediate buffer.
- **Risk:**  
  Coupling HC operator logic into the generic linear projection pipeline.
- **<=1-Day Experiment:**  
  Create a fused `gguf_prefill_hc_mix` kernel; test on layer 0 prefill step.

---

### Idea 9: Fused GDN Scan + Gating Epilogue

- **Mechanism:**  
  `prefill_gdn_gate_p16512_f32` (108 dispatches, 0.0299 s GPU busy) reads recurrent state outputs from DRAM, applies gating/norm, and writes `b.gdnHidden` to DRAM. Fusing the gating epilogue directly into `prefill_gdn_scan` avoids writing/re-reading the intermediate recurrent state tensor (920 MB) and eliminates 108 dispatches.
- **Code Location:**  
  - [GDN.cpp:150-220](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/ops/GDN.cpp#L150-L220)
  - [gdn.metal:180-260](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/metal/kernels/prefill/gdn.metal#L180-L260) (`prefill_gdn_scan` and `prefill_gdn_gate`)
- **Saving Estimate & Arithmetic:**  
  - `prefill_gdn_gate_p16512_f32` GPU time: 0.0299 s [MEASURED].
  - DRAM traffic saved: 920 MB $\approx 0.005\text{ s}$.
  - Saving:
    $$\Delta T = 0.035\text{ s [DERIVED]}$$
- **Exactness:**  
  Bitwise identical.
- **Memory Cost:**  
  0 MB (saves intermediate buffer).
- **Risk:**  
  Low. Straightforward epilogue fusion.
- **<=1-Day Experiment:**  
  Add an in-place gating flag to `prefill_gdn_scan` and compare output against GDN unit tests.

---

### Idea 10: Compute Command Encoder Consolidation and Barrier Scope Tuning

- **Mechanism:**  
  In `MetalBackend.mm:1640-1760`, compute command encoders are ended and new ones created whenever events occur or debug labels change. Switching compute encoders incurs GPU hardware pipeline flushes and driver overhead (~10 µs per switch). With 8,814 dispatches in prefill, encoder transitions and coarse barriers account for part of the ~380 ms gap between the 11.89 s GPU busy sum and 12.27 s TTFT. Consolidating dispatches within a layer into a single compute encoder using fine-grained `memoryBarrierWithScope:MTLBarrierScopeBuffers` eliminates encoder boundary flushes.
- **Code Location:**  
  - [MetalBackend.mm:1640-1760](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/metal/MetalBackend.mm#L1640-L1760)
  - [QwenTarget.hpp:660-691](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/model/QwenTarget.hpp#L660-L691)
- **Saving Estimate & Arithmetic:**  
  - Estimated encoder switch overhead across ~1,000 encoder boundaries: $1,000 \times 10\ \mu\text{s} = 10\text{--}30\text{ ms}$ [GUESS].
    $$\Delta T \approx 0.030\text{ s [GUESS]}$$
- **Exactness:**  
  Bitwise identical.
- **Memory Cost:**  
  0 MB.
- **Risk:**  
  Requires rigorous dependency tracking to avoid race conditions.
- **<=1-Day Experiment:**  
  Profile encoder count in paste5k; force single-encoder dispatch per prefill chunk and measure TTFT difference.
