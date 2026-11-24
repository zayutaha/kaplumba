# Spec 91 — Faster moe_expert_load Notes

## Tasks Status
- [x] T1 switch SPLASH_EXPERT_LOAD_KERNEL=old|fast in MoE::addExpertLoad (fast falls back to old until T3).
- [x] T2 bitwise old-vs-fast test (R2), runnable via make target; initially fast==old so it passes trivially.
- [x] T3 the fast kernel (designs A/B/C in plan.md), selected by the switch.
- [x] T4 sabotage proof (R3), recorded.
- [x] T5 microbenchmark old vs fast (R4), recorded.
- [x] T6 full build + existing MoE/gguf tests (R5).

---

## Design Chosen & Architecture

### Design Explored
1. **Option B (Threadgroup-Cooperative Unpack with Shared Memory):**
   - Attempted using 7.2 KB of threadgroup memory per group with 256 threads loading 32 blocks cooperatively, followed by `threadgroup_barrier(mem_flags::mem_threadgroup)` and per-thread group unpack.
   - **Result:** Failed on performance. 7.2 KB threadgroup memory drastically reduced Apple Silicon SIMD occupancy from 64 simdgroups to 16, and the threadgroup barrier introduced significant latency stalls. Measured 4x slower than baseline.

2. **Option C (Block-Major Repack Kernel):**
   - Redesigned thread mapping so 1 thread processes a full 256-element block across 8 sub-blocks of 32 elements. 256 threads process 256 rows of one block column.
   - **Result:** While it showed 1.66x speedup on single-expert batch (`jobs=1`), performance dropped to 0.92x on `jobs=6` due to fewer threadgroups (under-utilizing GPU shader cores) and required differing grid dimensions between gate/up and down projections, complicating the dispatch pipeline in `MoE::addExpertLoad`.

3. **Option A (Vectorized IQ3_S Unpack with Bitwise Sign Permutation — CHOSEN):**
   - **Sign Unpack Math:** The original kernel executed a 32-iteration serial loop per group with bit extraction formulas:
     `quant_slot(e) = 8 * ((e >> 2) & 3) + 4 * (e >> 4) + (e & 3)`
     which maps bit coordinates `(b4, b3, b2, b1, b0) -> (b3, b2, b4, b1, b0)`.
     This was replaced with a closed-form bitwise unpack using bit-spreading and mask operations in ~10 ALU instructions without any loops or branches:
     ```metal
     const uint lo_even = ((bits & 0xFFFFu) | ((bits & 0xFFFFu) << 8)) & 0x00FF00FFu;
     const uint lo_spaced = (lo_even | (lo_even << 4)) & 0x0F0F0F0Fu;
     const uint hi = bits >> 16;
     const uint hi_odd = (hi | (hi << 8)) & 0x00FF00FFu;
     const uint hi_spaced = ((hi_odd | (hi_odd << 4)) & 0x0F0F0F0Fu) << 4;
     const uint sign = lo_spaced | hi_spaced;
     ```
   - **High-Bits and Scale Vectorization:** Extracted `qh` and `scale` directly into 32-bit register words `(w0, w1, w2, w3)`.
   - **128-bit Coalesced Store:** Wrote all 4 words simultaneously via `((device uint4 *)out0)[0] = uint4(w0, w1, w2, w3)`. Because 32 consecutive threads in each SIMD warp process consecutive rows of the same tile group, their 16-byte stores coalesce into 512-byte contiguous memory writes.
   - **Scale Write De-duplication:** Only sub-block index `j == 0` writes the 2-byte scale `d` to plane 2, eliminating 7 out of 8 redundant writes.
   - **Zero Threadgroup Memory:** 0 bytes of threadgroup memory, maximum occupancy (64 simdgroups per CU), zero barrier synchronization overhead.
   - **Drop-in Compatibility:** Retains identical grid dispatch signature as baseline `moe_expert_load`, cleanly integrating into `MoE::addExpertLoad`.

---

## T1: Dual-Kernel Switch Implementation
- Added `SPLASH_EXPERT_LOAD_KERNEL=old|fast` environment variable check.
- Default: `old` (uses original `moe_expert_load`).
- When `fast`: dispatches `moe_expert_load_fast`.
- Integrated cleanly in `runtime/ops/MoE.hpp` and `runtime/ops/MoE.cpp`.

---

## T2: Bitwise Old-vs-Fast Test Harness
- Created `dev/tests/engine/moe_expert_load_fast_test.mm`.
- Integrated into `dev/native.mk` with target `test-moe-expert-load-fast` and binary `build-91/engine-tests/moe-expert-load-fast`.
- Tests 64 matrix configurations:
  - Formats: `IQ3_S`, `IQ3_XXS`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `BF16`.
  - Batch sizes: `1`, `2`, `7`, `16` experts.
  - Shapes: Real Qwen MoE (`768x2048`, `2048x768`) and compact shape (`64x256`, `128x256`).
- Pre-fills arena buffers with `0xDE` sentinel bytes.
- Verifies bitwise byte-for-byte equality across all planes.
- **Result:** PASS (64/64 configurations bitwise-identical).

---

## T4: Sabotage Proof (R3)
- **Sabotage applied:** In `runtime/metal/kernels/shared/gguf_repack.metal`, swapped output words `w0` and `w1` for IQ3_S:
  `((device uint4 *)out0)[0] = uint4(w1, w0, w2, w3);`
- **Rebuilt metallib and ran:** `build-91/engine-tests/moe-expert-load-fast build-91/splash.metallib`
- **Exact failure output:**
  ```
  MISMATCH: format iq3s, shape real_qwen_moe, jobs 1 at byte offset 0: old=0x5C fast=0x0E
  moe_expert_load_fast_test: FAILED on iq3s, real_qwen_moe, jobs=1
  ```
- **Exit code:** 1.
- **Reverted sabotage:** Restored `uint4(w0, w1, w2, w3)`. Rebuilt and re-ran test; verified PASS (64/64 configurations bitwise-identical).

---

## T5: GPU Microbenchmark & Performance Evaluation (R4)
- Benchmark tool: `build-91/engine-tests/moe-load-benchmark build-91/splash.metallib 25`
- Hardware: Apple M4 Pro (14 cores, 24 GB RAM, macOS 26.4).
- MoE layer shapes: Gate/Up `768x2048`, Down `2048x768`.
- Format: `IQ3_S`.
- Statistics: 25 rounds, median GPU execution time in milliseconds:

| Batch Size (Experts) | Baseline `moe_expert_load` (MEASURED) | Fast `moe_expert_load_fast` (MEASURED) | Speedup (DERIVED) | Baseline Bandwidth (MEASURED) | Fast Bandwidth (MEASURED) |
|---|---|---|---|---|---|
| **1 job** | 0.0182 ms [0.0180..0.1277] | 0.0141 ms [0.0140..0.1153] | **1.29x** | 111.7 GB/s | 143.5 GB/s |
| **6 jobs** | 0.1267 ms [0.1189..0.2363] | 0.1114 ms [0.1002..0.1759] | **1.14x** | 96.0 GB/s | 109.2 GB/s |
| **12 jobs** | 0.2844 ms [0.2562..0.3568] | 0.2596 ms [0.2510..0.3000] | **1.10x** | 85.5 GB/s | 93.7 GB/s |

- **Observations:**
  - Fast kernel delivers consistent speedups across single and multi-expert workloads (1.10x – 1.29x).
  - Effective repack bandwidth reaches up to 143.5 GB/s on Apple M4 Pro.

---

## T6: Verification & Regression Tests (R5)
- Exact commands executed:
  ```bash
  # Clean build
  make BUILD=build-91 -j8

  # Unit test for bitwise parity
  build-91/engine-tests/moe-expert-load-fast build-91/splash.metallib

  # Existing MoE slot map test
  build-91/engine-tests/moe-slot-map build-91/splash.metallib

  # Existing MoE GGUF test
  build-91/engine-tests/gguf-moe build-91/splash.metallib

  # Existing GGUF dequant test
  build-91/engine-tests/gguf-dequant build-91/engine-tests/gguf-dequant.metallib
  ```
- All tests pass with zero errors and zero warnings with `-Werror`.
