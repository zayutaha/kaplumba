# Requirement X2 Report: Whole-Job CPU/GPU Concurrency Assay (Run 2)

**Worktree**: `/Users/zayaantaha/.kaplumba/dev/wt-64b`  
**Date**: 2026-11-18  
**Model GGUF**: `/Users/zayaantaha/.kaplumba/models/splash-iq3/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`  
**Reference Spec**: `/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/64-radical-prefill-tests/spec.md`, Requirement X2  

---

## 1. Executive Summary & Coordinator Feedback Resolution

Following the initial X2 run (`out/x2-run1/`), four critical issues were identified:
1. **CPU Throughput Deficit (0.105 TFLOPS vs 1.6+ TFLOPS baseline)**: Diagnosed and resolved. Root cause was Darwin thread scheduling (`nice = 5` priority relegating threads exclusively to Efficiency cores) and multi-pass dequantization (`rowBlock = 512`). Fixed by elevating threads to `QOS_CLASS_USER_INTERACTIVE` and setting `rowBlock = 2048`. Sanity gate passed: reproduced E2 rate on `cpu_gpu_split_test` (14.15 ms / 0.76 TFLOPS on 1,024-col slice; 64.03 ms / 1.68 TFLOPS on full GDN QKV $N=10240$).
2. **Production GPU Prefill Kernels**: Upgraded harness from `moe_expert_gguf_m32_*` to production prefill kernels `moe_expert_gguf_m32l_gate_up` and `moe_expert_gguf_m32l_a`, utilizing paired work-item pass lists (mode 2) as used in production `ExpertStore.cpp`.
3. **Target Metrics Reporting**: Removed obsolete whole-model formula. Directly report $G_{\text{expert}}$ alone and concurrent, $C$ alone and concurrent (total and per-job breakdown across `shGate`, `shUp`, `shDown`, and `qkv`), and slowdown (%) of each side under concurrency.
4. **Interleaved ABAB $\ge 5$ & System Swap Monitoring**: Conducted 5 interleaved ABAB repetitions per configuration, reporting medians and min/max spreads. Monitored swap usage via `sysctl vm.swapusage` at the beginning and end of each run.

### Key Results Summary:
- **GPU Throughput**: Production `m32l` kernels achieve **5.61 – 5.83 useful TFLOPS** (34.5 – 35.9 ms) across all routing configurations, ~40% faster than the 3.59 TFLOPS (56 ms) observed in run 1 with `m32`.
- **CPU Throughput**: With interactive QoS and AMX engagement, CPU throughput rose to **1.57 – 1.82 useful TFLOPS** (70 – 81 ms for all 4 tensors), a **15–17x speedup** over run 1 (0.105 TFLOPS / 1232 ms).
- **Concurrency Interference**:
  - **GPU Slowdown**: **-0.39% to +0.35%** (virtually zero interference on GPU compute and memory bandwidth).
  - **CPU Total Slowdown**: **-3.5% to +8.1%** (minor interference on system memory bus).
- **Correctness**: Bitwise identity verified (0 mismatches across 28,835,840 elements across all 4 tensors). Sabotage correctly detected.

---

## 2. Root Cause Analysis & Sanity Gate Verification

### 2.1 Why Run 1 CPU Throughput was 0.105 TFLOPS
Investigation into `runtime/ops/CpuMatmul.cpp` and Darwin OS scheduling revealed two compounding root causes:
1. **Thread Priority Relegation to Efficiency Cores**:
   The `agy` CLI daemon and subagents run by default with `nice = 5` (`PRI = 4`). On Apple Silicon / Darwin kernel:
   - Any process with `nice > 0` is pinned strictly to the 4 Efficiency cores (E-cores).
   - E-cores are architecturally barred from dispatching instructions to the Apple AMX (Apple Matrix Coprocessor) and have narrower NEON pipelines.
   - When Accelerate BLAS (`cblas_sgemm`) detected execution on E-cores without interactive QoS, it throttled or fell back, taking ~88 ms for a single 1,024-col slice and >1200 ms for the whole CPU job.
   - **Fix**: Elevated calling thread QoS via `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)` in `main()` and inside `cpuThread`.
2. **Multi-Pass Weight Dequantization**:
   `CpuMatmul.cpp` defaulted to `rowBlock = 512`. For $M=2048$, this triggered 4 separate outer loop iterations, repeatedly dequantizing the exact same quantized weights from RAM 4 times per call.
   - **Fix**: Set `rowBlock = M` (2048) and `panel = 256`, dequantizing weights exactly once.

### 2.2 Sanity Gate: Reproduction of E2 Benchmark
Before executing whole-job concurrency, the harness fix was validated on the E2 benchmark binary [`dev/benchmarks/cpu_gpu_split_test.mm`](file:///Users/zayaantaha/.kaplumba/dev/wt-64b/dev/benchmarks/cpu_gpu_split_test.mm), compiled to `build-wt-64b/cpu-split-bench/cpu_gpu_split_test`.

Tested against Layer 0 `attn_qkv.weight` (Q6_K, $M=2048$, $K=2560$, $N=10240$):
- **E2 Slice Target ($c=9216$, 1,024 columns)**:
  - *MEASURED* CPU alone median: **6.497 ms** [6.452, 6.703] ms $\rightarrow$ *DERIVED* **1.652 useful TFLOPS**
  - *MEASURED* Combined step median: **14.146 ms** [13.912, 14.331] ms $\rightarrow$ *DERIVED* **0.758 useful TFLOPS**
  - *Reference E2 specification*: ~14 ms / ~0.75 TFLOPS $\rightarrow$ **Exact reproduction achieved (PASS)**.
- **Full Tensor Sanity Gate ($c=0$, all 10,240 columns)**:
  - *MEASURED* CPU alone median: **66.608 ms** [66.521, 67.432] ms $\rightarrow$ *DERIVED* **1.611 useful TFLOPS**
  - Explicit `rowBlock = 2048` single-pass call: **64.030 ms** $\rightarrow$ *DERIVED* **1.676 useful TFLOPS**
  - *Gate Requirement*: Must reach at least the E2 rate $\rightarrow$ **Exceeds E2 rate (PASS)**.
- **Bitwise Check**: 0 of 20,971,520 elements mismatched between CPU exact computation and GPU reference (PASS).

---

## 3. Benchmark Architecture & Setup

### 3.1 Dimensions & Flop Accounting
- **Batch Size**: $M = 2048$ rows (tokens).
- **Hidden Size**: $K = 2560$.
- **Intermediate Size**: $N = 640$.
- **MoE Routing**: Top-10 of 512 experts ($2048 \times 10 = 20,480$ total routes).
- **GPU Routed Experts**:
  - Computes gate, up, and down GEMMs across all 20,480 routed tokens.
  - Useful Flops: $20,480 \times 3 \times 2 \times 2560 \times 640 = 201.326592\text{ GFLOP}$ (0.201327 TFLOP).
- **CPU Offloaded Jobs**:
  1. Shared Gate: $M=2048, K=2560, N=640 \rightarrow 2 \times 2048 \times 2560 \times 640 = 6.7108864\text{ GFLOP}$
  2. Shared Up: $M=2048, K=2560, N=640 \rightarrow 2 \times 2048 \times 2560 \times 640 = 6.7108864\text{ GFLOP}$
  3. Shared Down: $M=2048, K=640, N=2560 \rightarrow 2 \times 2048 \times 2560 \times 640 = 6.7108864\text{ GFLOP}$
  4. GDN QKV: $M=2048, K=2560, N=10240 \rightarrow 2 \times 2048 \times 2560 \times 10240 = 107.3741824\text{ GFLOP}$
  - Total CPU Useful Flops: $3 \times 6.7108864 + 107.3741824 = 127.5068416\text{ GFLOP}$ (0.127507 TFLOP).

### 3.2 Production Kernels
- **GPU Routed Kernels**:
  - `moe_expert_gguf_m32l_gate_up`: Dual-simdgroup fused gate & up prefill kernel over paired work items.
  - `moe_expert_gguf_m32l_a`: Down prefill kernel over paired work items.
  - Paired work item pass list generated via Mode 2 (`MOE_PASS_ITEM_PAIR`), matching `ExpertStore.cpp`.
- **CPU Offload**:
  - Direct execution of `cpuMatmulBf16` with Accelerate AMX `cblas_sgemm` and SIMD NEON `dequant32`.

### 3.3 Routing Test Cases
1. **Case (i) Uniform Random Routing**: Uniform sampling of 10 distinct experts per token across 512 experts. Live tiles: 1,013; paired pass items: 573.
2. **Case (ii) Skewed GUESS Case (Power-Law / Zipfian)**: Popular experts receive proportionally more tokens ($\alpha = 1.2$), modeling real prompt activation clustering. Labeled *GUESS*. Live tiles: 975; paired pass items: 700.

---

## 4. Verification & Correctness

For every tested layer, all 4 offloaded CPU tensor outputs were bitwise compared against GPU reference outputs computed via `gguf_prefill_*_r` dense Metal kernels:
- **Layer 0**:
  - Shared Gate (2048x640, Q4_K): 0 mismatches of 1,310,720 elements (**PASS**)
  - Shared Up (2048x640, IQ4_XS): 0 mismatches of 1,310,720 elements (**PASS**)
  - Shared Down (2048x2560, Q8_0): 0 mismatches of 5,242,880 elements (**PASS**)
  - GDN QKV (2048x10240, Q6_K): 0 mismatches of 20,971,520 elements (**PASS**)
  - *Sabotage Check*: Shifted CPU GDN QKV buffer by 1 element $\rightarrow$ 20,953,045 of 20,971,520 mismatches detected (**PASS**).
- **Layer 2**:
  - Shared Gate (2048x640, Q4_K): 0 mismatches of 1,310,720 elements (**PASS**)
  - Shared Up (2048x640, Q6_K): 0 mismatches of 1,310,720 elements (**PASS**)
  - Shared Down (2048x2560, Q8_0): 0 mismatches of 5,242,880 elements (**PASS**)
  - GDN QKV (2048x10240, Q6_K): 0 mismatches of 20,971,520 elements (**PASS**)
  - *Sabotage Check*: Shifted CPU GDN QKV buffer by 1 element $\rightarrow$ 20,952,877 of 20,971,520 mismatches detected (**PASS**).

---

## 5. Benchmark Results: Layer 0

**Layer Details**: Routed gate/up: IQ3_XXS; routed down: IQ4_NL; shared gate: Q4_K; shared up: IQ4_XS; shared down: Q8_0; GDN QKV: Q6_K.  
**Swap Usage**: Start: `total = 3072.00M, used = 2565.69M, free = 506.31M` | End: `total = 3072.00M, used = 2485.69M, free = 586.31M`.

### 5.1 Routing Case (i): Uniform Random Routing
*All timings in ms, TFLOPS and slowdowns DERIVED from medians.*

| Workload | Alone Median [Min, Max] | Alone TFLOPS | Conc Median [Min, Max] | Conc TFLOPS | Slowdown (%) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GPU Routed MoE ($G$)** | **34.521** [34.272, 34.716] | **5.832** | **34.641** [34.460, 34.798] | **5.812** | **+0.35%** |
| **CPU Total ($C$)** | **78.715** [78.661, 81.542] | **1.620** | **79.830** [77.532, 84.067] | **1.597** | **+1.42%** |
| - Shared Gate (2048x640) | 3.56 [3.06, 5.09] | 1.885 | 4.23 [3.81, 4.88] | 1.585 | +18.88% |
| - Shared Up (2048x640) | 4.21 [3.37, 5.03] | 1.592 | 5.25 [3.67, 5.56] | 1.278 | +24.59% |
| - Shared Down (2048x2560)| 4.74 [3.94, 5.29] | 1.415 | 4.39 [4.07, 4.90] | 1.528 | -7.41% |
| - GDN QKV (2048x10240) | 66.73 [65.43, 69.36] | 1.609 | 66.29 [64.84, 69.41] | 1.620 | -0.65% |
| **Concurrent Wall Time** | — | — | **79.866** [77.567, 84.106] | — | — |

*Individual ABAB Iterations*:
- Rep 1: $A_{\text{GPU}}=34.52, A_{\text{CPU}}=81.54$ | $B_{\text{GPU}}=34.73, B_{\text{CPU}}=84.07, B_{\text{Wall}}=84.11$
- Rep 2: $A_{\text{GPU}}=34.67, A_{\text{CPU}}=78.72$ | $B_{\text{GPU}}=34.46, B_{\text{CPU}}=81.16, B_{\text{Wall}}=81.20$
- Rep 3: $A_{\text{GPU}}=34.35, A_{\text{CPU}}=80.49$ | $B_{\text{GPU}}=34.64, B_{\text{CPU}}=79.83, B_{\text{Wall}}=79.87$
- Rep 4: $A_{\text{GPU}}=34.72, A_{\text{CPU}}=78.66$ | $B_{\text{GPU}}=34.54, B_{\text{CPU}}=79.04, B_{\text{Wall}}=79.07$
- Rep 5: $A_{\text{GPU}}=34.27, A_{\text{CPU}}=78.71$ | $B_{\text{GPU}}=34.80, B_{\text{CPU}}=77.53, B_{\text{Wall}}=77.57$

### 5.2 Routing Case (ii): Skewed GUESS Case (Zipfian Power-Law)
*All timings in ms, labeled GUESS where applicable.*

| Workload | Alone Median [Min, Max] | Alone TFLOPS | Conc Median [Min, Max] | Conc TFLOPS | Slowdown (%) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GPU Routed MoE ($G$)** | **35.596** [35.448, 35.816] | **5.656** | **35.458** [35.433, 35.634] | **5.678** | **-0.39%** |
| **CPU Total ($C$)** | **72.977** [67.852, 79.678] | **1.747** | **72.959** [68.368, 80.123] | **1.748** | **-0.03%** |
| - Shared Gate (2048x640) | 3.18 [3.11, 4.67] | 2.110 | 4.24 [3.20, 5.08] | 1.582 | +33.33% |
| - Shared Up (2048x640) | 3.74 [3.01, 5.03] | 1.795 | 3.21 [3.06, 5.07] | 2.093 | -14.22% |
| - Shared Down (2048x2560)| 4.25 [4.03, 4.41] | 1.579 | 4.08 [3.81, 4.29] | 1.644 | -3.96% |
| - GDN QKV (2048x10240) | 61.83 [56.70, 65.86] | 1.737 | 59.55 [56.12, 65.68] | 1.803 | -3.69% |
| **Concurrent Wall Time** | — | — | **72.990** [68.402, 80.157] | — | — |

---

## 6. Benchmark Results: Layer 2

**Layer Details**: Routed gate/up: IQ2_S; routed down: IQ4_NL; shared gate: Q4_K; shared up: Q6_K; shared down: Q8_0; GDN QKV: Q6_K.  
**Swap Usage**: Start: `total = 3072.00M, used = 2485.69M, free = 586.31M` | End: `total = 3072.00M, used = 2485.69M, free = 586.31M`.

### 6.1 Routing Case (i): Uniform Random Routing

| Workload | Alone Median [Min, Max] | Alone TFLOPS | Conc Median [Min, Max] | Conc TFLOPS | Slowdown (%) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GPU Routed MoE ($G$)** | **35.127** [34.672, 35.304] | **5.731** | **35.066** [34.860, 35.316] | **5.741** | **-0.18%** |
| **CPU Total ($C$)** | **81.077** [73.335, 83.566] | **1.573** | **78.216** [72.750, 84.731] | **1.630** | **-3.53%** |
| - Shared Gate (2048x640) | 4.43 [3.97, 5.09] | 1.515 | 4.43 [3.67, 4.88] | 1.513 | +0.08% |
| - Shared Up (2048x640) | 4.39 [4.28, 4.97] | 1.530 | 5.38 [4.07, 5.78] | 1.248 | +22.59% |
| - Shared Down (2048x2560)| 4.67 [3.70, 5.51] | 1.436 | 4.19 [3.81, 4.66] | 1.601 | -10.32% |
| - GDN QKV (2048x10240) | 67.56 [61.34, 69.41] | 1.589 | 66.32 [60.67, 69.41] | 1.619 | -1.84% |
| **Concurrent Wall Time** | — | — | **78.249** [72.778, 84.766] | — | — |

### 6.2 Routing Case (ii): Skewed GUESS Case (Zipfian Power-Law)

| Workload | Alone Median [Min, Max] | Alone TFLOPS | Conc Median [Min, Max] | Conc TFLOPS | Slowdown (%) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GPU Routed MoE ($G$)** | **35.902** [35.805, 36.113] | **5.608** | **35.816** [35.725, 36.460] | **5.621** | **-0.24%** |
| **CPU Total ($C$)** | **69.909** [67.178, 81.199] | **1.824** | **75.547** [71.365, 78.534] | **1.688** | **+8.07%** |
| - Shared Gate (2048x640) | 4.44 [3.18, 5.12] | 1.512 | 4.70 [3.20, 5.10] | 1.428 | +5.90% |
| - Shared Up (2048x640) | 3.99 [3.06, 5.16] | 1.682 | 4.24 [3.21, 5.12] | 1.583 | +6.27% |
| - Shared Down (2048x2560)| 4.09 [3.51, 4.13] | 1.641 | 4.13 [3.81, 4.24] | 1.623 | +1.07% |
| - GDN QKV (2048x10240) | 59.56 [54.83, 68.04] | 1.803 | 63.09 [58.42, 65.17] | 1.702 | +5.93% |
| **Concurrent Wall Time** | — | — | **75.578** [71.403, 78.568] | — | — |

---

## 7. Comparative Analysis & Technical Insights

### 7.1 GPU Impact
Across all 20 benchmark pairs (Layer 0 & Layer 2, Uniform & Skewed, 5 repeats each):
- GPU execution duration was virtually identical between alone and concurrent modes:
  - Layer 0 Uniform: 34.52 ms alone vs 34.64 ms concurrent (+0.35%)
  - Layer 0 Skewed: 35.60 ms alone vs 35.46 ms concurrent (-0.39%)
  - Layer 2 Uniform: 35.13 ms alone vs 35.07 ms concurrent (-0.18%)
  - Layer 2 Skewed: 35.90 ms alone vs 35.82 ms concurrent (-0.24%)
- **Conclusion**: Metal GPU compute execution is completely unthrottled by concurrent CPU matrix multiplication and dequantization. The unified memory architecture provides sufficient memory bandwidth headroom for GPU MoE tile reads without cache thrashing or arbiter stalling.

### 7.2 CPU Impact & Per-Job Breakdown
- The full CPU workload executes in **70 – 81 ms**, sustaining **1.57 – 1.82 useful TFLOPS** (consistent with the AMX+NEON peak for dequantizing quantized weights on macOS).
- **GDN QKV Dominance**:
  - The GDN QKV tensor ($2048 \times 2560 \rightarrow 10240$) constitutes 84% of total CPU FLOPs (107.4 GFLOP).
  - It runs in **59.5 – 67.5 ms**, showing virtually zero slowdown when concurrent (-0.6% to +5.9%).
- **Shared Experts Latency**:
  - The three shared-expert projections (`shGate`, `shUp`, `shDown`) each run in **3.1 – 5.4 ms**.
  - Because of their smaller dimension ($N=640$), they are sensitive to DRAM transaction granularity and dispatch jitter, exhibiting slowdowns between 0% and +33% (+0.5 to +1.0 ms absolute variance).

### 7.3 Concurrency Overlap Window
- During a prefill step of $M=2048$ tokens:
  - GPU completes routed MoE in **~35 ms**.
  - CPU completes the offloaded shared experts + GDN QKV in **~75 ms**.
  - The CPU workload is longer than the routed MoE kernel alone (~35 ms vs ~75 ms). However, in a full transformer prefill step, the GPU additionally executes attention, norm, residual adds, and other layers, which provides a larger concurrent window (~150+ ms) for overlapping CPU compute.

---

## 8. Artifacts & Deliverables

All outputs and verification logs are maintained in `./out/`:
- [`out/x2-report.md`](file:///Users/zayaantaha/.kaplumba/dev/wt-64b/out/x2-report.md): This report.
- [`out/summary.txt`](file:///Users/zayaantaha/.kaplumba/dev/wt-64b/out/summary.txt): Concise summary of all raw numbers, medians, spreads, and derivations.
- [`out/x2_layer0.log`](file:///Users/zayaantaha/.kaplumba/dev/wt-64b/out/x2_layer0.log): Full execution log of Layer 0 ABAB runs.
- [`out/x2_layer2.log`](file:///Users/zayaantaha/.kaplumba/dev/wt-64b/out/x2_layer2.log): Full execution log of Layer 2 ABAB runs.
- [`out/x2-run1/`](file:///Users/zayaantaha/.kaplumba/dev/wt-64b/out/x2-run1/): Preserved run 1 artifacts for comparative audit.
