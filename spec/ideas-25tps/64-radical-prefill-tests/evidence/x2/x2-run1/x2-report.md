# Requirement X2: Whole-Job CPU/GPU Concurrency Report

## Executive Summary

Requirement X2 of Spec 64 evaluates whether concurrent execution of the **production routed-expert GEMM kernels** on the GPU alongside independent jobs on the CPU can reach the prefill math target ($T \le 6.8$ s for paste5k, ≈700 tok/s).

### Core Findings & Verdict
1. **Production Routed-Expert GEMM Throughput**:
   - The production routed-expert GEMM kernels (`moe_expert_gguf_m32_gate_up` and `moe_expert_gguf_m32_a`) achieve **3.46 – 3.81 useful TFLOPS** on real model weights (Layer 0 IQ3_XXS / IQ4_NL and Layer 2 IQ2_S / IQ4_NL) at $M=2048$ rows with top-10-of-512 routing.
   - Compared to the dense GEMM ceiling of **7.0 – 7.2 TFLOPS**, the sparse routed-expert kernels achieve only **~50% useful efficiency** due to structural padding in 32-row tiles across 512 experts, routing grouping overhead, and scattered memory access.
2. **CPU Independent Job Throughput**:
   - The CPU running exact `CpuMatmul` (shared-expert gate, up, down + GDN QKV 2048×2560→10240, 127.5 GFLOP total) achieves **$C \approx 0.104 - 0.107$ useful TFLOPS** (~105 GFLOPS).
   - CPU math adds only ~2.8% to the total system compute throughput.
3. **Fable Derived Window Verdict**:
   - Evaluated under Fable's formula:
     $$T = \frac{56.653 + G \cdot U}{G + C} + 0.15 \quad (U = 0.70\text{ s})$$
   - **DERIVED $T = 15.30 - 16.75$ s** across all tested quant types and routing distributions.
   - **Verdict: FAIL**. Target of $\le 6.8$ s is missed by a factor of $> 2.2\times$.

---

## Benchmark Configuration

- **Worktree**: `/Users/zayaantaha/.kaplumba/dev/wt-64b`
- **Harness Source**: [`dev/benchmarks/moe_cpu_gpu_bench.mm`](file:///Users/zayaantaha/.kaplumba/dev/wt-64b/dev/benchmarks/moe_cpu_gpu_bench.mm)
- **Model GGUF**: `/Users/zayaantaha/.kaplumba/models/splash-iq3/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`
- **Architecture Parameters**:
  - Sequence length: $M = 2048$ rows
  - Hidden dimension: $K = 2560$
  - Intermediate dimension: $N = 640$
  - Routing: Top-$10$ of $512$ experts ($20,480$ routes per forward pass)
  - GDN QKV dimension: $2048 \times 2560 \rightarrow 10240$
- **Layers Evaluated**:
  - **Layer 0**: Routed gate/up in `IQ3_XXS` (type 18), down in `IQ4_NL` (type 20); shared gate `Q4_K` (type 12), shared up `IQ4_XS` (type 23), shared down `Q8_0` (type 8), GDN QKV `Q6_K` (type 14).
  - **Layer 2**: Routed gate/up in `IQ2_S` (type 22), down in `IQ4_NL` (type 20); shared gate `Q4_K` (type 12), shared up `Q6_K` (type 14), shared down `Q8_0` (type 8), GDN QKV `Q6_K` (type 14).
- **Kernels**:
  - GPU Routed MoE: `moe_group_routes_e512` $\rightarrow$ `moe_gather_rows` $\rightarrow$ `moe_expert_gguf_m32_gate_up` $\rightarrow$ `moe_expert_gguf_m32_a` (from [`moe_split.metallib`](file:///Users/zayaantaha/.kaplumba/dev/wt-64b/build-wt-64b/cpu-split-bench/moe_split.metallib)).
  - CPU Dense Math: `splash::ops::cpuMatmulBf16` (Accelerate BLAS sgemm + NEON dequant32).
  - GPU Dense Reference: `gguf_prefill_<fmt>_r`.

---

## 1. Bitwise Equivalence & Sabotage Validation

All CPU matmul outputs were checked bitwise against the GPU dense reference kernels (`gguf_prefill_<fmt>_r`) across all $M \times N$ elements (all 16 bits of bf16, including sign of zero and subnormals).

| Tensor | Shape | Quant Format | Total Elements | Bitwise Mismatches | Result |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Shared Gate** | $2048 \times 640$ | Q4_K (type 12) | 1,310,720 | 0 | **PASS** |
| **Shared Up** | $2048 \times 640$ | IQ4_XS (type 23) | 1,310,720 | 0 | **PASS** |
| **Shared Down** | $2048 \times 2560$ | Q8_0 (type 8) | 5,242,880 | 0 | **PASS** |
| **GDN QKV** | $2048 \times 10240$ | Q6_K (type 14) | 20,971,520 | 0 | **PASS** |

### Sabotage Tests
A sabotage test was executed by shifting the CPU output buffer by one element before comparing against the GPU reference:
- **Layer 0 Sabotage Run**:
  `SABOTAGE GDN QKV: CPU output shifted by one element, mismatches 20953045 of 20971520: detected (PASS)`
- **Layer 2 Sabotage Run**:
  `SABOTAGE GDN QKV: CPU output shifted by one element, mismatches 20952877 of 20971520: detected (PASS)`

---

## 2. Useful Work Definitions

- **GPU Routed Experts**:
  - Gate GEMM: $2 \times M_{\text{routes}} \times K \times N = 2 \times 20,480 \times 2560 \times 640 = 67.108864$ GFLOP
  - Up GEMM: $2 \times M_{\text{routes}} \times K \times N = 67.108864$ GFLOP
  - Down GEMM: $2 \times M_{\text{routes}} \times N \times K = 67.108864$ GFLOP
  - Total GPU Useful Math: **$201.326592$ GFLOP** ($0.201327$ TFLOP)
- **CPU Independent Jobs**:
  - Shared Gate: $2 \times 2048 \times 2560 \times 640 = 6.7108864$ GFLOP
  - Shared Up: $2 \times 2048 \times 2560 \times 640 = 6.7108864$ GFLOP
  - Shared Down: $2 \times 2048 \times 640 \times 2560 = 6.7108864$ GFLOP
  - GDN QKV: $2 \times 2048 \times 2560 \times 10240 = 107.3741824$ GFLOP
  - Total CPU Useful Math: **$127.5068416$ GFLOP** ($0.127507$ TFLOP)

---

## 3. Experimental Results (ABAB $\ge 5$ Repeats)

All trials were executed via `gpujob` using the ABAB alternating pattern (A = GPU alone + CPU alone, B = concurrent GPU & CPU).

### Case (i): Uniform Random Routing (Top-10 of 512)
Each token selects 10 distinct experts uniformly at random from 512 experts.

#### Layer 0 (IQ3_XXS / IQ4_NL)
- **GPU Alone**: MEASURED median **56.120** [35.742, 58.184] ms $\rightarrow$ DERIVED **3.587 useful TFLOPS**
- **CPU Alone**: MEASURED median **1232.467** [1206.365, 1295.104] ms $\rightarrow$ DERIVED **0.103 useful TFLOPS**
- **Concurrent GPU ($G$)**: MEASURED median **55.214** [51.942, 59.020] ms $\rightarrow$ DERIVED **3.646 useful TFLOPS**
- **Concurrent CPU ($C$)**: MEASURED median **1226.528** [1193.128, 1258.907] ms $\rightarrow$ DERIVED **0.104 useful TFLOPS**
- **Concurrent Wall**: MEASURED median **1226.636** [1193.207, 1258.999] ms
- **Combined Throughput ($G + C$)**: DERIVED **3.750 useful TFLOPS**
- **Fable Window $T$**:
  $$T = \frac{56.653 + 3.646 \times 0.70}{3.750} + 0.15 = \mathbf{15.937\text{ s}} \quad (\text{Target } \le 6.8\text{ s: \textbf{FAIL}})$$

#### Layer 2 (IQ2_S / IQ4_NL)
- **GPU Alone**: MEASURED median **55.994** [35.767, 57.810] ms $\rightarrow$ DERIVED **3.596 useful TFLOPS**
- **CPU Alone**: MEASURED median **1218.012** [1191.028, 1243.614] ms $\rightarrow$ DERIVED **0.105 useful TFLOPS**
- **Concurrent GPU ($G$)**: MEASURED median **52.841** [51.928, 55.459] ms $\rightarrow$ DERIVED **3.810 useful TFLOPS**
- **Concurrent CPU ($C$)**: MEASURED median **1220.398** [1178.555, 1300.206] ms $\rightarrow$ DERIVED **0.104 useful TFLOPS**
- **Concurrent Wall**: MEASURED median **1220.474** [1178.666, 1300.317] ms
- **Combined Throughput ($G + C$)**: DERIVED **3.915 useful TFLOPS**
- **Fable Window $T$**:
  $$T = \frac{56.653 + 3.810 \times 0.70}{3.915} + 0.15 = \mathbf{15.304\text{ s}} \quad (\text{Target } \le 6.8\text{ s: \textbf{FAIL}})$$

---

### Case (ii): Skewed GUESS Case (Power-Law / Zipfian)
Labeled **GUESS** (since X3 per-expert histogram is not yet produced). Power-law routing popularity distribution $p(e) \propto 1 / (e + 1)^{0.85}$ sampled without replacement.

#### Layer 0 (IQ3_XXS / IQ4_NL)
- **GPU Alone**: MEASURED median **51.081** [36.587, 59.658] ms $\rightarrow$ DERIVED **3.941 useful TFLOPS**
- **CPU Alone**: MEASURED median **1204.894** [1165.937, 1207.503] ms $\rightarrow$ DERIVED **0.106 useful TFLOPS**
- **Concurrent GPU ($G$)**: MEASURED median **58.273** [52.173, 59.427] ms $\rightarrow$ DERIVED **3.455 useful TFLOPS**
- **Concurrent CPU ($C$)**: MEASURED median **1229.117** [1179.472, 1329.448] ms $\rightarrow$ DERIVED **0.104 useful TFLOPS**
- **Concurrent Wall**: MEASURED median **1229.410** [1179.572, 1329.766] ms
- **Combined Throughput ($G + C$)**: DERIVED **3.559 useful TFLOPS**
- **Fable Window $T$**:
  $$T = \frac{56.653 + 3.455 \times 0.70}{3.559} + 0.15 = \mathbf{16.749\text{ s}} \quad (\text{Target } \le 6.8\text{ s: \textbf{FAIL}})$$

#### Layer 2 (IQ2_S / IQ4_NL)
- **GPU Alone**: MEASURED median **53.222** [36.684, 58.944] ms $\rightarrow$ DERIVED **3.783 useful TFLOPS**
- **CPU Alone**: MEASURED median **1186.469** [1118.265, 1227.154] ms $\rightarrow$ DERIVED **0.107 useful TFLOPS**
- **Concurrent GPU ($G$)**: MEASURED median **57.532** [54.325, 59.255] ms $\rightarrow$ DERIVED **3.499 useful TFLOPS**
- **Concurrent CPU ($C$)**: MEASURED median **1208.092** [1175.310, 1238.226] ms $\rightarrow$ DERIVED **0.106 useful TFLOPS**
- **Concurrent Wall**: MEASURED median **1208.186** [1175.414, 1238.330] ms
- **Combined Throughput ($G + C$)**: DERIVED **3.605 useful TFLOPS**
- **Fable Window $T$**:
  $$T = \frac{56.653 + 3.499 \times 0.70}{3.605} + 0.15 = \mathbf{16.545\text{ s}} \quad (\text{Target } \le 6.8\text{ s: \textbf{FAIL}})$$

---

## 4. Analysis & Comparison to Dense GEMM

```
+----------------------------------------------------------------------------------+
| Architecture Component             | Measured / Derived TFLOPS | % Dense Ceiling |
+------------------------------------+---------------------------+-----------------+
| Apple Silicon Dense Prefill GEMM   | 7.00 - 7.20 TFLOPS        | 100%            |
| Layer 0 MoE Expert GEMM (Uniform)  | 3.65 TFLOPS               | 51.4%           |
| Layer 0 MoE Expert GEMM (Skewed)   | 3.46 TFLOPS               | 48.7%           |
| Layer 2 MoE Expert GEMM (Uniform)  | 3.81 TFLOPS               | 53.7%           |
| Layer 2 MoE Expert GEMM (Skewed)   | 3.50 TFLOPS               | 49.3%           |
| CPU Whole-Job Matmul               | 0.104 - 0.107 TFLOPS      | 1.5%            |
+----------------------------------------------------------------------------------+
```

### Why Routed MoE Attains Only ~50% of Dense GEMM
1. **Tile Padding**: With 512 experts and 20,480 total routes, experts receive an average of 40 tokens. Under 32-row tile grouping (`MoeTileDescriptor`), each expert's routes round up to multiples of 32 rows. In the uniform case, ~1013 tiles are created ($1013 \times 32 = 32,416$ scheduled rows for 20,480 live routes $\implies 36.8\%$ padding overhead).
2. **Scatter / Gather Overhead**: Routed inputs must be gathered into contiguous grouped row buffers, and outputs combined back into destination token order.
3. **Memory Access Strides**: Unlike dense GEMMs where weights are contiguous single matrix panels, expert tiles access scattered 64-column slabs indexed through indirect dispatch arguments.

### Impact of CPU Concurrency
- The CPU executing shared expert projections and GDN QKV runs in parallel without degrading GPU throughput:
  - GPU alone: ~51 - 56 ms
  - GPU concurrent with CPU: ~52 - 58 ms
- However, because the CPU takes ~1200 ms to compute 127.5 GFLOPs ($C \approx 0.105$ TFLOPS), its contribution to the overall FLOP rate ($G + C \approx 3.75$ TFLOPS) is negligible (~2.8%).

---

## 5. Artifacts & Deliverables

- Detailed Summary: [`out/summary.txt`](file:///Users/zayaantaha/.kaplumba/dev/wt-64b/out/summary.txt)
- Trial CSV Data: [`out/x2_results.csv`](file:///Users/zayaantaha/.kaplumba/dev/wt-64b/out/x2_results.csv)
- Raw Run Log (Layer 0): [`out/x2_layer0.log`](file:///Users/zayaantaha/.kaplumba/dev/wt-64b/out/x2_layer0.log)
- Raw Run Log (Layer 2): [`out/x2_layer2.log`](file:///Users/zayaantaha/.kaplumba/dev/wt-64b/out/x2_layer2.log)
- Standalone Harness: [`dev/benchmarks/moe_cpu_gpu_bench.mm`](file:///Users/zayaantaha/.kaplumba/dev/wt-64b/dev/benchmarks/moe_cpu_gpu_bench.mm)
- Metallib: [`build-wt-64b/cpu-split-bench/moe_split.metallib`](file:///Users/zayaantaha/.kaplumba/dev/wt-64b/build-wt-64b/cpu-split-bench/moe_split.metallib)
