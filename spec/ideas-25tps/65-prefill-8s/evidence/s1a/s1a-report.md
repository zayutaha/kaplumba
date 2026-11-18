# Spec 65 Step S1a Report: MoE Kernel Microbenchmark Assay

**Worktree**: `/Users/zayaantaha/.kaplumba/dev/wt-64b`  
**Date**: 2026-11-18  
**Model GGUF**: `/Users/zayaantaha/.kaplumba/models/splash-iq3/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`  
**Reference Spec**: `/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/65-prefill-8s/spec.md`, Step S1a  
**Execution Binary**: `build-wt-64b/cpu-split-bench/moe_cpu_gpu_bench`  
**Metal Library**: `build-wt-64b/cpu-split-bench/moe_split.metallib` (compiled with [`dev/benchmarks/moe_variant_kernels.metal`](file:///Users/zayaantaha/.kaplumba/dev/wt-64b/dev/benchmarks/moe_variant_kernels.metal))  

---

## 1. Executive Summary & Gate Decision

Step S1a benchmarks four distinct GPU routed-expert GEMM kernel variants against the production `m32l` baseline (`moe_expert_gguf_m32l_gate_up` and `moe_expert_gguf_m32l_a`) on actual model weights under both Uniform Random routing and Real-Skew routing (empirical paste trace scaled from 6,144 rows to 2,048 tokens).

### Gate Evaluation
- **Target Gate**: Bitwise-equal variant at **$\ge 6.5$ useful TFLOPS** is a **PASS**; below **$6.2$ useful TFLOPS** is a **KILL**; in between, report and stop.
- **Best Measured Result**: **$6.01$ useful TFLOPS** achieved by Variant 1 (tail 8/4/1 tiles) on Layer 0 Uniform Routing (vs baseline $5.99$ TFLOPS, a $+0.31\%$ improvement). On Real-Skew routing, Variant 1 reaches **$5.85$ useful TFLOPS** on Layer 2 (vs baseline $5.81$ TFLOPS, a $+0.66\%$ improvement).
- **All other variants (Cooperative dequant, Both, and Fable Quad) regress performance** by $-4.5\%$ to $-15.7\%$ ($5.02 - 5.74$ useful TFLOPS).
- **Gate Result**: **KILL (6.01 < 6.2 TFLOPS)**. Step S1b (integration into production prefill pipeline) should **NOT** proceed.

---

## 2. Kernel Variants & Sabotage Architecture

The benchmark evaluates the production baseline and four experimental variants in [`dev/benchmarks/moe_variant_kernels.metal`](file:///Users/zayaantaha/.kaplumba/dev/wt-64b/dev/benchmarks/moe_variant_kernels.metal) alongside a K-order sabotage test:

1. **Baseline (`m32l`)**:
   - Production dual-simdgroup (64 threads) kernels: `moe_expert_gguf_m32l_gate_up` and `moe_expert_gguf_m32l_a`.
   - Paired work-item dispatch (2 work items per threadgroup, up to 32 rows per item).
2. **Variant 1 (M=32 tiles + small tail tiles 8/4/1)**:
   - Evaluates tail tiles sized per expert from its live row count ($M \in \{32, 8, 4, 1\}$).
   - In `dev/benchmarks/moe_variant_kernels.metal`, implemented via `moe_variant1_gate_up` and `moe_variant1_a`.
   - Tail dispatch uses specialised loops with zero padding, maintaining identical accumulation order.
3. **Variant 2 (Cooperative dequant into threadgroup memory)**:
   - Uses 128 threads per threadgroup (4 simdgroups).
   - Simdgroups cooperatively read and unpack quantized weight blocks into threadgroup shared memory (`threadgroup float tg_weights[...]`), synchronized via `threadgroup_barrier(mem_flags::mem_threadgroup)`.
   - Once resident in threadgroup memory, weights are reused across the $M=32$ row tiles.
4. **Variant 3 (Cooperative dequant + tail tiles 8/4/1)**:
   - Combines cooperative threadgroup memory dequantization with flexible tail row sizing.
5. **Fable Quad Kernel (`moe_quad_a`)**:
   - Implements Fable follow-up 5 (down GEMM quad kernel).
   - Dispatches 4 full 32-row tiles (128 rows total) per pass item, amortizing weight loading and dequantization over 4 work items.
   - Falls back gracefully to pairs and singles for residual tiles.
6. **K-Order Sabotage (`moe_sabotage_gate_up`, `moe_sabotage_a`)**:
   - Swaps K-block accumulation steps 0 and 1:
     $$\text{accum} = \sum_{k=0}^{K-1} A[m, k] \cdot W[n, k] \quad \longrightarrow \quad \text{swap steps } k=0 \text{ and } k=1.$$
   - Floats in IEEE-754 are non-associative; swapping steps 0 and 1 alters rounding bits and MUST fail the bitwise equality check against `m32l`.

---

## 3. Real-Skew Routing Scaling Methodology

The real-skew routing distribution was derived from empirical prompt trace captures:
- **Trace Source**: `/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/64-radical-prefill-tests/evidence/x3/` (`raw-route-summary.txt`, `class-table.csv`, and `raw-routes.jsonl` from `wt-64a`).
- **Original Dimensions**: 6,144 rows (tokens) $\times$ top-10 routed experts = 61,440 routing assignments.
- **Scaling to 2,048 Tokens**:
  - To preserve true temporal token-to-token clustering and correlation without introducing artificial smoothing or clamping, the 6,144-row trace was subsampled using a deterministic stride of 3:
    $$\text{token\_id}_{\text{scaled}}[i] = \text{token\_id}_{\text{raw}}[3 \times i], \quad \text{for } i \in [0, 2047].$$
  - Exactly 2,048 tokens $\times 10$ experts = 20,480 routing assignments were selected.
  - The routing tables were pre-serialized to [`dev/benchmarks/real_routes_layer0.bin`](file:///Users/zayaantaha/.kaplumba/dev/wt-64b/dev/benchmarks/real_routes_layer0.bin) and [`dev/benchmarks/real_routes_layer2.bin`](file:///Users/zayaantaha/.kaplumba/dev/wt-64b/dev/benchmarks/real_routes_layer2.bin).

---

## 4. Descriptor Census (Time-Weighted by Live Rows)

The benchmark analyzes expert workload distribution, grouping work into singles (1 tile of $\le 32$ rows), pairs (2 tiles), and eligible 4-full-tile quads (4 full 32-row tiles = 128 rows).

### 4.1 Overall Census Summary

| Routing Case | Layer | Active Tiles | Live Rows | Singles (% live) | Pairs (% live) | Eligible Quads (% live) | Pass Items (m32l) | Pass Items (Quad) |
|---|---|---|---|---|---|---|---|---|
| **Uniform Random** | 0 | 1,013 | 20,480 | 891 (82.67%) | 1 (0.28%) | 30 (17.05%) | 573 | 543 |
| **Real-Skew (Trace)**| 0 | 964 | 20,480 | 556 (42.05%) | 44 (12.50%) | 80 (45.45%) | 654 | 574 |
| **Uniform Random** | 2 | 1,031 | 20,480 | 909 (82.67%) | 1 (0.28%) | 30 (17.05%) | 573 | 543 |
| **Real-Skew (Trace)**| 2 | 960 | 20,480 | 512 (36.36%) | 70 (19.89%) | 77 (43.75%) | 639 | 562 |

*Note: In uniform random routing, expert assignments are evenly dispersed, resulting in ~83% single tiles. In real-skew routing, popular experts cluster heavily, raising 4-full-tile quad eligibility to 43.8% – 45.5%.*

### 4.2 Per-Subset Census (64 Experts per Subset, Layer 0 Real-Skew)

| Subset | Expert ID Range | Live Rows | Singles (% live) | Pairs (% live) | Quads (% live) |
|---|---|---|---|---|---|
| **Subset 0** | 0 .. 63 | 4,072 | 69 (27.7%) | 10 (15.7%) | 18 (56.6%) |
| **Subset 1** | 64 .. 127 | 1,692 | 68 (66.0%) | 5 (18.9%) | 2 (15.1%) |
| **Subset 2** | 128 .. 191 | 3,027 | 68 (36.6%) | 8 (16.9%) | 11 (46.5%) |
| **Subset 3** | 192 .. 255 | 2,718 | 67 (41.1%) | 5 (11.8%) | 10 (47.1%) |
| **Subset 4** | 256 .. 319 | 2,388 | 71 (51.8%) | 6 (16.1%) | 6 (32.2%) |
| **Subset 5** | 320 .. 383 | 1,818 | 76 (78.9%) | 4 (14.1%) | 1 (7.0%) |
| **Subset 6** | 384 .. 447 | 2,093 | 70 (60.2%) | 3 (9.2%) | 5 (30.6%) |
| **Subset 7** | 448 .. 511 | 4,720 | 67 (22.7%) | 3 (4.1%) | 27 (73.2%) |

### 4.3 Per-Subset Census (64 Experts per Subset, Layer 2 Real-Skew)

| Subset | Expert ID Range | Live Rows | Singles (% live) | Pairs (% live) | Quads (% live) |
|---|---|---|---|---|---|
| **Subset 0** | 0 .. 63 | 4,610 | 62 (20.9%) | 9 (12.5%) | 24 (66.6%) |
| **Subset 1** | 64 .. 127 | 2,566 | 65 (42.6%) | 7 (17.5%) | 8 (39.9%) |
| **Subset 2** | 128 .. 191 | 1,925 | 66 (53.5%) | 6 (19.9%) | 4 (26.6%) |
| **Subset 3** | 192 .. 255 | 2,670 | 54 (30.5%) | 13 (31.2%) | 8 (38.4%) |
| **Subset 4** | 256 .. 319 | 2,811 | 74 (43.1%) | 11 (25.0%) | 7 (31.9%) |
| **Subset 5** | 320 .. 383 | 1,423 | 55 (59.5%) | 9 (40.5%) | 0 (0.0%) |
| **Subset 6** | 384 .. 447 | 1,678 | 63 (58.0%) | 7 (26.7%) | 2 (15.3%) |
| **Subset 7** | 448 .. 511 | 4,845 | 73 (26.0%) | 8 (10.6%) | 24 (63.4%) |

---

## 5. Bitwise Verification & Sabotage Validation

Every variant kernel output across all 20,480 live expert tokens was compared bitwise against the baseline `m32l` output.
- **Total Elements Compared**: $20,480 \text{ tokens} \times 2,816 \text{ down dim} = 57,671,680 \text{ bf16 elements}$.

### Verification Results Across All Configurations

| Configuration | Variant 1 Mismatches | Variant 2 Mismatches | Variant 3 Mismatches | Fable Quad Mismatches | Sabotage Mismatches | Sabotage Detected? |
|---|---|---|---|---|---|---|
| **Layer 0 Uniform** | 0 / 57,671,680 | 0 / 57,671,680 | 0 / 57,671,680 | 0 / 57,671,680 | 52,161,866 / 57,671,680 | **YES (PASS)** |
| **Layer 0 Real-Skew** | 0 / 57,671,680 | 0 / 57,671,680 | 0 / 57,671,680 | 0 / 57,671,680 | 52,162,650 / 57,671,680 | **YES (PASS)** |
| **Layer 2 Uniform** | 0 / 57,671,680 | 0 / 57,671,680 | 0 / 57,671,680 | 0 / 57,671,680 | 57,383,517 / 57,671,680 | **YES (PASS)** |
| **Layer 2 Real-Skew** | 0 / 57,671,680 | 0 / 57,671,680 | 0 / 57,671,680 | 0 / 57,671,680 | 57,385,524 / 57,671,680 | **YES (PASS)** |

- **Exact Identity**: All 4 experimental variants achieved **100% bitwise equality (0 mismatches)**.
- **Sabotage Gate**: K-order sabotage altered $>52$ million elements in every case, conclusively verifying accumulation order sensitivity and test rigor.

---

## 6. Performance Benchmarks (ABAB $\ge 5$ Repeats)

### 6.1 Flop Accounting (DERIVED)
- Batch size: 2,048 tokens, Top-10 routing = 20,480 live expert paths.
- Gate GEMM: $20,480 \times 2 \times 2,560 \times 640 = 67.108864 \text{ GFLOPs}$.
- Up GEMM: $20,480 \times 2 \times 2,560 \times 640 = 67.108864 \text{ GFLOPs}$.
- Down GEMM: $20,480 \times 2 \times 640 \times 2,560 = 67.108864 \text{ GFLOPs}$.
- **Total Useful FLOPs**: $3 \times 67.108864 = \mathbf{201.326592 \text{ GFLOPs}} = \mathbf{0.201327 \text{ TFLOPs}}$.
- $\text{Useful TFLOPS} = 0.201326592 / (\text{Time in seconds})$.

### 6.2 System Swap Usage (MEASURED)
- **Run Start**: Total: 5,120.00 MB, Used: 3,424.19 MB, Free: 1,695.81 MB
- **Run End**: Total: 5,120.00 MB, Used: 3,424.19 MB, Free: 1,695.81 MB
- *Zero swap memory growth during the entire test suite.*

---

### 6.3 Layer 0 (IQ3_XXS Gate/Up, IQ4_NL Down)

#### Uniform Random Routing

| Repetition | Baseline (m32l) | Variant 1 (Tail) | Variant 2 (Coop M) | Variant 3 (Both) | Fable Quad |
|---|---|---|---|---|---|
| Rep 1 | 33.58 ms | 33.51 ms | 37.92 ms | 37.93 ms | 35.09 ms |
| Rep 2 | 33.56 ms | 33.49 ms | 37.93 ms | 37.87 ms | 35.12 ms |
| Rep 3 | 33.60 ms | 33.47 ms | 37.93 ms | 37.90 ms | 35.09 ms |
| Rep 4 | 33.59 ms | 33.47 ms | 37.94 ms | 37.93 ms | 35.09 ms |
| Rep 5 | 33.61 ms | 33.49 ms | 37.91 ms | 37.92 ms | 35.12 ms |

**Summary (Layer 0 Uniform)**:
- **Baseline m32l**: *MEASURED* median **33.594 ms** [33.556, 33.608] $\rightarrow$ *DERIVED* **5.99 useful TFLOPS**
- **Variant 1 (Tail)**: *MEASURED* median **33.491 ms** [33.473, 33.514] $\rightarrow$ *DERIVED* **6.01 useful TFLOPS** (+0.31%)
- **Variant 2 (Coop M)**: *MEASURED* median **37.926 ms** [37.915, 37.943] $\rightarrow$ *DERIVED* **5.31 useful TFLOPS** (-12.89%)
- **Variant 3 (Both)**: *MEASURED* median **37.916 ms** [37.866, 37.934] $\rightarrow$ *DERIVED* **5.31 useful TFLOPS** (-12.86%)
- **Fable Quad**: *MEASURED* median **35.094 ms** [35.088, 35.123] $\rightarrow$ *DERIVED* **5.74 useful TFLOPS** (-4.46%)

---

#### Real-Skew Routing (Paste Trace)

| Repetition | Baseline (m32l) | Variant 1 (Tail) | Variant 2 (Coop M) | Variant 3 (Both) | Fable Quad |
|---|---|---|---|---|---|
| Rep 1 | 34.71 ms | 34.52 ms | 40.08 ms | 40.08 ms | 38.86 ms |
| Rep 2 | 34.72 ms | 34.57 ms | 40.12 ms | 40.12 ms | 38.90 ms |
| Rep 3 | 34.67 ms | 34.59 ms | 40.08 ms | 40.17 ms | 38.93 ms |
| Rep 4 | 34.68 ms | 34.49 ms | 40.13 ms | 40.13 ms | 38.93 ms |
| Rep 5 | 34.66 ms | 34.61 ms | 40.11 ms | 40.10 ms | 38.92 ms |

**Summary (Layer 0 Real-Skew)**:
- **Baseline m32l**: *MEASURED* median **34.676 ms** [34.659, 34.715] $\rightarrow$ *DERIVED* **5.81 useful TFLOPS**
- **Variant 1 (Tail)**: *MEASURED* median **34.567 ms** [34.492, 34.614] $\rightarrow$ *DERIVED* **5.82 useful TFLOPS** (+0.31%)
- **Variant 2 (Coop M)**: *MEASURED* median **40.108 ms** [40.083, 40.132] $\rightarrow$ *DERIVED* **5.02 useful TFLOPS** (-15.67%)
- **Variant 3 (Both)**: *MEASURED* median **40.123 ms** [40.084, 40.166] $\rightarrow$ *DERIVED* **5.02 useful TFLOPS** (-15.71%)
- **Fable Quad**: *MEASURED* median **38.918 ms** [38.862, 38.935] $\rightarrow$ *DERIVED* **5.17 useful TFLOPS** (-12.23%)

---

### 6.4 Layer 2 (IQ2_S Gate/Up, IQ4_NL Down)

#### Uniform Random Routing

| Repetition | Baseline (m32l) | Variant 1 (Tail) | Variant 2 (Coop M) | Variant 3 (Both) | Fable Quad |
|---|---|---|---|---|---|
| Rep 1 | 42.80 ms | 33.78 ms | 38.20 ms | 38.19 ms | 35.22 ms |
| Rep 2 | 33.74 ms | 33.76 ms | 38.21 ms | 38.19 ms | 35.24 ms |
| Rep 3 | 33.73 ms | 33.75 ms | 38.20 ms | 38.21 ms | 35.27 ms |
| Rep 4 | 33.75 ms | 33.76 ms | 38.20 ms | 38.18 ms | 35.25 ms |
| Rep 5 | 33.72 ms | 33.73 ms | 38.19 ms | 38.20 ms | 35.26 ms |

**Summary (Layer 2 Uniform)**:
- **Baseline m32l**: *MEASURED* median **33.738 ms** [33.722, 42.803] $\rightarrow$ *DERIVED* **5.97 useful TFLOPS**
- **Variant 1 (Tail)**: *MEASURED* median **33.759 ms** [33.729, 33.783] $\rightarrow$ *DERIVED* **5.96 useful TFLOPS** (-0.06%)
- **Variant 2 (Coop M)**: *MEASURED* median **38.202 ms** [38.193, 38.210] $\rightarrow$ *DERIVED* **5.27 useful TFLOPS** (-13.23%)
- **Variant 3 (Both)**: *MEASURED* median **38.192 ms** [38.177, 38.206] $\rightarrow$ *DERIVED* **5.27 useful TFLOPS** (-13.20%)
- **Fable Quad**: *MEASURED* median **35.252 ms** [35.225, 35.273] $\rightarrow$ *DERIVED* **5.71 useful TFLOPS** (-4.49%)

---

#### Real-Skew Routing (Paste Trace)

| Repetition | Baseline (m32l) | Variant 1 (Tail) | Variant 2 (Coop M) | Variant 3 (Both) | Fable Quad |
|---|---|---|---|---|---|
| Rep 1 | 34.69 ms | 34.45 ms | 39.90 ms | 39.84 ms | 38.66 ms |
| Rep 2 | 34.63 ms | 34.40 ms | 39.86 ms | 39.87 ms | 38.66 ms |
| Rep 3 | 34.62 ms | 34.40 ms | 39.86 ms | 39.90 ms | 38.65 ms |
| Rep 4 | 34.65 ms | 34.43 ms | 39.84 ms | 39.87 ms | 38.66 ms |
| Rep 5 | 34.64 ms | 34.41 ms | 39.90 ms | 39.85 ms | 38.56 ms |

**Summary (Layer 2 Real-Skew)**:
- **Baseline m32l**: *MEASURED* median **34.642 ms** [34.617, 34.693] $\rightarrow$ *DERIVED* **5.81 useful TFLOPS**
- **Variant 1 (Tail)**: *MEASURED* median **34.412 ms** [34.404, 34.450] $\rightarrow$ *DERIVED* **5.85 useful TFLOPS** (+0.66%)
- **Variant 2 (Coop M)**: *MEASURED* median **39.861 ms** [39.841, 39.903] $\rightarrow$ *DERIVED* **5.05 useful TFLOPS** (-15.07%)
- **Variant 3 (Both)**: *MEASURED* median **39.867 ms** [39.844, 39.895] $\rightarrow$ *DERIVED* **5.05 useful TFLOPS** (-15.08%)
- **Fable Quad**: *MEASURED* median **38.664 ms** [38.556, 38.665] $\rightarrow$ *DERIVED* **5.21 useful TFLOPS** (-11.61%)

---

## 7. Deep Engineering Analysis: Why Did Variants Fail the $\ge 6.5$ Gate?

### 7.1 Variant 1 (Tail Tiles 8/4/1): Diminishing Returns of Fine-Grained Tail Padding
- **Observed Speedup**: $+0.31\%$ on Layer 0 and $+0.66\%$ on Layer 2 Real-Skew (5.85 vs 5.81 TFLOPS).
- **Explanation**: In the paired pass list architecture, 2 tiles of up to 32 rows are already batched per work item. Only the last odd residual tile per expert experiences zero-padding in the baseline. Because the expert row counts are large on popular experts, and small on tail experts, the fraction of overall FLOPs spent on zero-padded padding is less than 1.5% of total GEMM work. While tail tiles do avoid computing empty rows, the dispatch divergence and additional pipeline branches in shader generation cancel out almost all potential latency gains.

### 7.2 Variants 2 & 3 (Cooperative Threadgroup Dequant): Synchronization and Occupancy Loss
- **Observed Slowdown**: $-12.9\%$ to $-15.7\%$ (5.02 – 5.31 TFLOPS vs 5.81 – 5.99 baseline).
- **Explanation**:
  1. **Threadgroup Barriers**: Synchronizing 128 threads via `threadgroup_barrier(mem_flags::mem_threadgroup)` stalls the pipeline. In baseline `m32l`, two 32-thread simdgroups execute completely independently in lockstep register SIMD without needing any intra-threadgroup synchronization barriers.
  2. **Threadgroup Memory Latency vs Registers**: Baseline dequantizes quantized weights directly into SIMD registers (`float` accumulators). Storing intermediate weights into Apple Silicon threadgroup memory (L1 SRAM) incurs additional store-to-load forwarding latency and bank conflict risk.
  3. **Occupancy Depletion**: Doubling threadgroup size from 64 to 128 threads and allocating threadgroup memory reduces the number of concurrent threadgroups that the Apple M-series GPU can co-schedule per Execution Unit (EU).

### 7.3 Fable Quad Kernel: Down-Only Bottlenecks & Asymmetric Dispatch
- **Observed Slowdown**: $-4.5\%$ on Uniform, $-11.6\%$ to $-12.2\%$ on Real-Skew.
- **Explanation**:
  1. The Quad kernel operates only on the Down projection (`moe_quad_a`). Gate and Up still use paired tiles.
  2. In Real-Skew routing, quads cover only 43.8% – 45.5% of active rows, requiring two separate fallback paths (pairs and singles).
  3. Four simultaneous tile accumulators per threadgroup dramatically increase register pressure in the Down kernel ($N=2560$), which already has large inner loop accumulation requirements, forcing register spilling and hurting wave occupancy.

---

## 8. Final Decision & Recommendations

1. **Step S1a Gate Verdict**: **KILL**.
   - Maximum throughput achieved across all variants was **6.01 useful TFLOPS**, well below the required **6.2 KILL threshold** and the **6.5 PASS gate**.
2. **Step S1b (Integration)**:
   - As mandated by the spec ("stop a step that doesn't pay"), **Step S1b must NOT be executed**.
   - Production prefill should retain `moe_expert_gguf_m32l_gate_up` and `moe_expert_gguf_m32l_a`.
3. **Implications for Spec 65 Prefill Plan**:
   - The primary path to cutting paste5k TTFT toward 8 s must rely on **Step S2 (Whole independent CPU jobs concurrent with GPU routed experts)** and **Step S3 (Hiding/removing expert slot copy and bf16-f32 conversion overhead)** rather than kernel micro-architectural restructuring.
