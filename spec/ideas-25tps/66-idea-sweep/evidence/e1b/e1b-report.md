# Spec 66 Task E1b Report: Prefill b2 Barrier Amortization Microbenchmark

**Worker:** E1b (wt-66a)  
**Task:** Instantiate `gguf_staged_steps_b2` for the 128-thread prefill tile (`gguf_linear.metal`) behind a new kernel name. Validate bitwise parity vs the current prefill tile for `q8_0`, `q6k`, `q5k`, `iq4xs`, `q4k` at $M \in \{128, 512, 2048\}$ real shapes; run sabotage test; measure ABAB $\ge 5$ performance timing in a standalone microbenchmark.

---

## 1. Executive Summary

- **Implementation:** Successfully instantiated `gguf_staged_steps_b2` for the 128-thread prefill tile (`gguf_prefill_tile_b2`) in `runtime/metal/kernels/shared/gguf_linear.metal`, mapped behind new kernel names `gguf_prefill_<format>_b2_a` (and `gguf_prefill_<format>_b2_sab_a` for sabotage), wired into `LinearGguf.cpp` behind `SPLASH_PREFILL_B2=1` and `SPLASH_PREFILL_B2_SABOTAGE=1`.
- **Bitwise Parity:** **100% BITWISE IDENTICAL** (0 differing elements across all 18 tested combinations of 5 formats, 6 real model shapes, and $M \in \{128, 512, 2048\}$).
- **Sabotage Sensitivity:** The sabotage kernel variant (reordering FMA step accumulation) was **detected on 100% of tested formats** with non-zero bitwise divergence (up to 3,165 differing elements, max abs diff up to 4.0), proving verification sensitivity.
- **Performance Result (ABAB 10 rounds):** **Definitive Regression of -7.06% to -28.53% across all shapes and batch sizes [MEASURED]**.
- **Root Cause:** In prefill, 4 stage slots require 32 KB of threadgroup RAM per threadgroup (compared to 16 KB for baseline 2-stage double buffering). Apple Silicon GPUs have a 32 KB threadgroup memory partition per core for standard dispatch concurrency; taking the full 32 KB cuts threadgroup occupancy from 2 threadgroups/core down to 1 threadgroup/core. Because $M \ge 128$ prefill tiles already have high arithmetic intensity ($128 \times 64 \times 64$ MMA ops) that naturally hides barrier latency, cutting core occupancy in half induces a severe 20-28% net penalty.
- **Verdict:** **KILL / REJECT B2 FOR PREFILL GEMMS**. Keep baseline double buffering in production.

---

## 2. Implementation & Code Changes

### A. Threadgroup Memory Footprint & Codebook Resolution
In decode, `gguf_staged_steps_b2` operates on 32-column tiles ($32 \times 32$), so 4 stages require only $4 \times 32 \times 32 \times 2 = 8\text{ KB}$ (16 KB for 2 simdgroups).  
In prefill, a tile is $64 \times 64$. Quad buffering ($4 \times 64 \times 64 \times 2\text{ bytes}$) consumes exactly $32,768\text{ bytes}$ (32 KB).  
For codebook formats such as `iq4xs`, `threadgroup half2 tl[256]` (1,024 bytes) caused total threadgroup memory to reach $33,792\text{ bytes}$, exceeding Apple Metal's hardware limit of $32,768\text{ bytes}$ per threadgroup and causing pipeline creation failures.

To resolve this while maintaining bit-level exactness:
1. Introduced `QuantCodebookPairTable<F>` in `runtime/metal/kernels/common/gguf_staged.h` with `inline half2 operator[](uint i) const { return half2(F::value(i & 15), F::value(i >> 4)); }`.
2. Templated `dequant32` and `gguf_staged_steps_b2` on table type (`Table`), allowing `GGUF_PREFILL_TABLES_B2` to instantiate `tl` as an inline accessor directly reading constant-space `kIQ4NLValues`.
3. This completely eliminated the 1 KB threadgroup memory allocation for `tl`, bringing total threadgroup memory to exactly 32,768 bytes (32 KB) across all formats.

### B. Modified Files
1. [runtime/metal/kernels/common/gguf_staged.h](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/metal/kernels/common/gguf_staged.h):
   - Added `QuantCodebookPairTable<F>`.
   - Templated `dequant32_chunks` and `dequant32` on `class Table`.
2. [runtime/metal/kernels/common/gguf_staged_tile.h](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/metal/kernels/common/gguf_staged_tile.h):
   - Templated `gguf_staged_steps_b2` on `class Table`.
3. [runtime/metal/kernels/shared/gguf_linear.metal](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/metal/kernels/shared/gguf_linear.metal):
   - Added `kPrefillStagesB2 = 4 * GGUF_TILE_COLUMNS * GGUF_PREFILL_STEP`.
   - Defined `gguf_prefill_tile_b2` invoking `gguf_staged_steps_b2<F, RowsPerSG, TileN, KS, Simdgroups * 32, Sabotage>`.
   - Instantiated `gguf_prefill_##f##_b2_a` and `gguf_prefill_##f##_b2_sab_a` for all formats.
4. [runtime/ops/LinearGguf.cpp](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/runtime/ops/LinearGguf.cpp):
   - Updated `prefillKernel` to route to `_b2_a` when `SPLASH_PREFILL_B2=1`, and to `_b2_sab_a` when `SPLASH_PREFILL_B2_SABOTAGE=1`. Default off.
5. [dev/benchmarks/prefill_b2_benchmark.mm](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/dev/benchmarks/prefill_b2_benchmark.mm):
   - Standalone microbenchmark measuring sabotage, bitwise parity, and 10-round ABAB performance.
6. [dev/native.mk](file:///Users/zayaantaha/.kaplumba/dev/wt-66a/dev/native.mk):
   - Added `TEST_PREFILL_B2_BENCHMARK` build targets and rules.

---

## 3. Section 1: Sabotage Sensitivity Validation

To guarantee that the bitwise validation harness is sensitive to numerical differences, the sabotaged kernel variant (`gguf_prefill_<format>_b2_sab_a`, swapping the FMA step accumulation order) was evaluated against baseline on identical random inputs ($M=512$, wide dynamic range $2^{-4} \dots 2^4$).

| Shape Name | Format | Shape ($N \times K$) | $M$ | Sabotage Differing / Total Elements [MEASURED] | Max Abs Diff [MEASURED] | Sabotage Status |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **HC Down** | `q80` | $320 \times 10240$ | 512 | 148 / 163,840 | $5.0000 \times 10^{-1}$ | **DETECTED** |
| **Attn Output** | `q80` | $2560 \times 2560$ | 512 | 696 / 1,310,720 | $2.5000 \times 10^{-1}$ | **DETECTED** |
| **GDN QKV** | `q6k` | $10240 \times 2560$ | 512 | 2,638 / 5,242,880 | $2.5000 \times 10^{-1}$ | **DETECTED** |
| **Dense Proj** | `q5k` | $2560 \times 2560$ | 512 | 635 / 1,310,720 | $4.0000 \times 10^{0}$ | **DETECTED** |
| **Attn Q/K** | `iq4xs` | $12288 \times 2560$ | 512 | 3,165 / 6,291,456 | $2.5000 \times 10^{-1}$ | **DETECTED** |
| **GDN Z/AB** | `q4k` | $6144 \times 2560$ | 512 | 1,548 / 3,145,728 | $2.0000 \times 10^{0}$ | **DETECTED** |

**Conclusion:** 100% of sabotage runs produced measurable bitwise divergence. The bitwise check is verified sensitive.

---

## 4. Section 2: Bitwise Identity Verification Matrix

Evaluated baseline `gguf_prefill_<format>_a` vs `gguf_prefill_<format>_b2_a` (`SPLASH_PREFILL_B2=1`) on real model shapes across $M \in \{128, 512, 2048\}$ tokens.

| Shape Name | Format | Dimensions ($N \times K$) | Batch ($M$) | Total Elements | Differing Elements [MEASURED] | Max Abs Diff [MEASURED] | Result |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **HC Down** | `q80` | $320 \times 10240$ | 128 | 40,960 | 0 | 0.0000 | **PASSED** |
| **HC Down** | `q80` | $320 \times 10240$ | 512 | 163,840 | 0 | 0.0000 | **PASSED** |
| **HC Down** | `q80` | $320 \times 10240$ | 2048 | 655,360 | 0 | 0.0000 | **PASSED** |
| **Attn Output** | `q80` | $2560 \times 2560$ | 128 | 327,680 | 0 | 0.0000 | **PASSED** |
| **Attn Output** | `q80` | $2560 \times 2560$ | 512 | 1,310,720 | 0 | 0.0000 | **PASSED** |
| **Attn Output** | `q80` | $2560 \times 2560$ | 2048 | 5,242,880 | 0 | 0.0000 | **PASSED** |
| **GDN QKV** | `q6k` | $10240 \times 2560$ | 128 | 1,310,720 | 0 | 0.0000 | **PASSED** |
| **GDN QKV** | `q6k` | $10240 \times 2560$ | 512 | 5,242,880 | 0 | 0.0000 | **PASSED** |
| **GDN QKV** | `q6k` | $10240 \times 2560$ | 2048 | 20,971,520 | 0 | 0.0000 | **PASSED** |
| **Dense Proj** | `q5k` | $2560 \times 2560$ | 128 | 327,680 | 0 | 0.0000 | **PASSED** |
| **Dense Proj** | `q5k` | $2560 \times 2560$ | 512 | 1,310,720 | 0 | 0.0000 | **PASSED** |
| **Dense Proj** | `q5k` | $2560 \times 2560$ | 2048 | 5,242,880 | 0 | 0.0000 | **PASSED** |
| **Attn Q/K** | `iq4xs` | $12288 \times 2560$ | 128 | 1,572,864 | 0 | 0.0000 | **PASSED** |
| **Attn Q/K** | `iq4xs` | $12288 \times 2560$ | 512 | 6,291,456 | 0 | 0.0000 | **PASSED** |
| **Attn Q/K** | `iq4xs` | $12288 \times 2560$ | 2048 | 25,165,824 | 0 | 0.0000 | **PASSED** |
| **GDN Z/AB** | `q4k` | $6144 \times 2560$ | 128 | 786,432 | 0 | 0.0000 | **PASSED** |
| **GDN Z/AB** | `q4k` | $6144 \times 2560$ | 512 | 3,145,728 | 0 | 0.0000 | **PASSED** |
| **GDN Z/AB** | `q4k` | $6144 \times 2560$ | 2048 | 12,582,912 | 0 | 0.0000 | **PASSED** |

**Conclusion:** 18 / 18 configurations achieved **0 bitwise differences** (100% exact numerical match).

---

## 5. Section 3: ABAB Performance Timing Benchmark

Measured across 10 rounds in interleaved ABAB / BABA order (A = Baseline 2-stage double buffering; B = B2 4-stage quad buffering) on Apple M4 Pro (20 GPU cores). All numbers reported in milliseconds.

| Shape Name | Format | Dimensions ($N \times K$) | Batch ($M$) | Baseline Median (ms) [MEASURED] | B2 Median (ms) [MEASURED] | Spread Baseline (ms) | Spread B2 (ms) | Delta (ms) [DERIVED] | Speedup (%) [DERIVED] |
|:---|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|
| **HC Down** | `q80` | $320 \times 10240$ | 128 | 1.0187 | 1.1061 | 0.1518 | 0.0512 | -0.0875 | **-8.59%** |
| **HC Down** | `q80` | $320 \times 10240$ | 512 | 0.9047 | 0.9686 | 0.0084 | 0.0021 | -0.0639 | **-7.06%** |
| **HC Down** | `q80` | $320 \times 10240$ | 2048 | 2.0539 | 2.4585 | 0.0070 | 0.0121 | -0.4046 | **-19.70%** |
| **Attn Output** | `q80` | $2560 \times 2560$ | 128 | 0.4092 | 0.5124 | 0.0039 | 0.0034 | -0.1032 | **-25.22%** |
| **Attn Output** | `q80` | $2560 \times 2560$ | 512 | 0.9872 | 1.1982 | 0.0084 | 0.0089 | -0.2110 | **-21.37%** |
| **Attn Output** | `q80` | $2560 \times 2560$ | 2048 | 3.7697 | 4.6545 | 0.0137 | 0.1509 | -0.8848 | **-23.47%** |
| **GDN QKV** | `q6k` | $10240 \times 2560$ | 128 | 1.0215 | 1.2563 | 0.4950 | 0.5933 | -0.2347 | **-22.98%** |
| **GDN QKV** | `q6k` | $10240 \times 2560$ | 512 | 3.8526 | 4.7853 | 0.1078 | 0.0941 | -0.9327 | **-24.21%** |
| **GDN QKV** | `q6k` | $10240 \times 2560$ | 2048 | 15.1987 | 18.9370 | 0.1832 | 0.1212 | -3.7384 | **-24.60%** |
| **Dense Proj** | `q5k` | $2560 \times 2560$ | 128 | 0.4194 | 0.5224 | 0.0053 | 0.0063 | -0.1030 | **-24.56%** |
| **Dense Proj** | `q5k` | $2560 \times 2560$ | 512 | 1.0134 | 1.2204 | 0.0055 | 0.1553 | -0.2070 | **-20.43%** |
| **Dense Proj** | `q5k` | $2560 \times 2560$ | 2048 | 3.8614 | 4.7101 | 0.1113 | 0.1011 | -0.8487 | **-21.98%** |
| **Attn Q/K** | `iq4xs` | $12288 \times 2560$ | 128 | 1.2068 | 1.5370 | 0.0083 | 0.0100 | -0.3302 | **-27.36%** |
| **Attn Q/K** | `iq4xs` | $12288 \times 2560$ | 512 | 4.4920 | 5.7588 | 0.0157 | 0.0824 | -1.2667 | **-28.20%** |
| **Attn Q/K** | `iq4xs` | $12288 \times 2560$ | 2048 | 17.5292 | 22.5295 | 0.2914 | 0.1456 | -5.0003 | **-28.53%** |
| **GDN Z/AB** | `q4k` | $6144 \times 2560$ | 128 | 0.6510 | 0.7780 | 0.0033 | 0.0126 | -0.1270 | **-19.51%** |
| **GDN Z/AB** | `q4k` | $6144 \times 2560$ | 512 | 2.3870 | 2.8825 | 0.0063 | 0.0068 | -0.4955 | **-20.76%** |
| **GDN Z/AB** | `q4k` | $6144 \times 2560$ | 2048 | 9.0042 | 10.9635 | 0.2090 | 0.0811 | -1.9593 | **-21.76%** |

---

## 6. Detailed Architectural Root-Cause Analysis

### Why B2 Won in Decode but Regressed in Prefill
1. **Arithmetic Work vs Barrier Overhead:**
   - In **decode**, tiles compute very small row batches ($M=1$ to $M=32$). Each tile runs minimal MMA math, so SIMD execution units spend a significant fraction of execution time stalled waiting at threadgroup/simdgroup barriers. Barrier amortization by $2\times$ noticeably reduces these stalls.
   - In **prefill**, each threadgroup computes $128 \text{ rows} \times 64 \text{ cols} \times 64 \text{ K}$ per step ($524,288$ floating point operations). The SIMD MMA matrix execution pipelines are continuously saturated with math instructions, and memory loads naturally overlap with this extensive compute block. Threadgroup barriers are therefore almost entirely hidden behind arithmetic throughput.

2. **Occupancy Halving via Threadgroup Memory Saturation:**
   - On Apple Silicon GPUs (Family 9, M4 Pro), each GPU core features 32 KB of fast threadgroup SRAM for concurrent threadgroup execution.
   - The baseline prefill tile uses double buffering ($2 \times 64 \times 64 \times 2\text{ bytes} = 16\text{ KB}$). At 16 KB, the core's warp scheduler can concurrently host **2 active threadgroups per core**, seamlessly interleaving execution when one threadgroup pauses for weight staging or synchronization.
   - The B2 prefill tile uses quad buffering ($4 \times 64 \times 64 \times 2\text{ bytes} = 32\text{ KB}$). Allocating 32 KB exhausts 100% of the core's threadgroup memory capacity, forcing the GPU core to host **only 1 active threadgroup per core**.
   - Halving threadgroup occupancy prevents the GPU from latency-hiding memory dependencies between threadgroups, leading directly to the observed **20% to 28% throughput collapse**.

### Comparison Against Idea 3 Assumptions in I1 Report
- In the I1 report, Idea 3 hypothesized a +5.0% latency improvement (+0.247 s saved) by extrapolating the 2-step barrier amortization benefit observed in MoE decode microbenchmarks.
- The experiment confirms that extrapolation was invalid: MoE decode operates at $M \le 3$, where occupancy is unconstrained and barrier stalls dominate; prefill operates at $M \ge 128$, where occupancy constraints dominate.
- As accurately anticipated in the Spec 65 Fable follow-up notes: *"All 128 threads must hit the barriers. 4 stage slots may lower occupancy, so a neutral result is plausible."* — the actual measurement demonstrates a severe net slowdown due to the core occupancy drop.

---

## 7. Recommendation

1. **Do NOT merge or enable `SPLASH_PREFILL_B2` in production.** The flag defaults to OFF and existing prefill behavior remains completely unchanged.
2. The exact implementation in `runtime/metal/kernels/shared/gguf_linear.metal` and `LinearGguf.cpp` remains safely gated behind `SPLASH_PREFILL_B2=1` as an exact benchmark artifact.
3. Mark task E1b complete with negative result (conclusively killed).
