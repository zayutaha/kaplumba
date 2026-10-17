# Implementation Notes: Sustained 18.0+ tok/s Decode on Gemma 4 31B

## 2026-10-17: Spec Initialization & Post-T119 Baseline State

### 1. Hardware & Environment
- Machine: Apple Silicon M4 Pro (20 GPU cores, 273 GB/s memory bandwidth, 24 GiB unified RAM).
- Model: Gemma 4 31B EXL3 (~12.04 GB weights) at `~/.kaplumba/models/Gxma-repacked`.
- Verified Baseline (Post T117–T119):
  - Greedy 16 tokens: 16.58 tok/s (60.3 ms/tok).
  - Greedy 64 tokens: 16.03 tok/s (62.4 ms/tok).
  - Multi-turn interactive chat (temperature 1.0, top_k 64, top_p 0.95):
    - Turn 1 (23 ctx): 16.02 tok/s (62.4 ms/tok).
    - Turn 2 (212 ctx): 15.74 tok/s (63.5 ms/tok).
    - Turn 3 (478 ctx): 15.61 tok/s (64.1 ms/tok).
    - Session average: 15.67 tok/s.
  - Raw GPU forward step execution time: 58.9 – 60.1 ms/tok.

### 2. Mathematical Target
- 18.0 tok/s = 55.55 ms/tok.
- Required GPU execution reduction: ~4.5 - 5.5 ms per token.
- Sustained target: 256 tokens generation across contexts up to 4,096 tokens, supporting 32k context.

## 2026-10-17: T2 Evaluation of MCG LUT Decoding (Negative Result)

### 1. Hypothesis & Design
- Hypothesis: Replacing the arithmetic integer+complex multiplication (`c0 * 0xCBAC1FEDu`) in `extract_v_mcg_32` with a 128 KiB precomputed lookup table (`65,536 * sizeof(half) = 131,072 bytes`) fitting in GPU L1/L2 cache would reduce arithmetic execution stall cycles in `gate_up_gelu` GEMV.
- Prototype: Built test harness `crates/engine/tests/mcg_lookup_bit_exact.rs` with `extract_v_mcg_lut(uint wa, uint wb, uint sh0, uint rsh0, const device half *lut)` loading 8 half values `lut[s0..s7]`.

### 2. Empirical Benchmark Results (Interleaved A/B on Apple Silicon M4 Pro)
- Isolated benchmark on `K=5376, N_a=5376, N_b=5376` (Gate/Up projection dimension):
  - **Baseline (MCG mul):** `0.182 ms` (119.32 GB/s)
  - **Candidate (128k LUT):** `0.975 ms` (22.22 GB/s)
  - **Delta:** `+0.794 ms` (**-436.90% SLOWER**)
- **Sabotage Verification:** Deliberate sabotage (`acc0_0 += 999.0f * v0_0.lo.x`) failed with clean panic `assertion left == right failed: Mismatch in y_a at index 0`.

### 3. Root Cause Analysis
1. In `extract_v_mcg_32`, each thread executes ALU operations (shifts, masks, integer multiplication) independently on registers without memory access.
2. In `extract_v_mcg_lut`, each thread needs 8 16-bit values from arbitrary 16-bit indices (`s0` through `s7`). Across 32 lanes in a SIMD group, this requires 256 non-coalesced, non-uniform memory reads per loop unroll.
3. Apple Silicon GPU L1 cache cannot service 32 divergent 16-bit loads simultaneously; the load-store units serialize the gather requests, stalling the entire SIMD pipeline.
4. **Decision:** REJECTED per AGENTS.md §7 & rule #5. Production GEMV kernels will retain the register-based arithmetic MCG decoder.

## 2026-10-17: T3 Query-Head Single-Pass vs Split-Combine Empirical Evaluation

### 1. Hypothesis & Design
- Hypothesis: Replacing the split partials and combine dispatches with a single-pass kernel launching 32 query-head threadgroups (1 threadgroup per query head, 32 threads using `simd_shuffle` register crossbars and zero loop barriers) could eliminate DRAM round-trips for partials across the 50 sliding layers.
- Implementation: Built `crates/engine/tests/query_head_attention_bit_exact.rs` implementing `attention_decode_single_query_head_256_2`.

### 2. Parity & Sabotage Results
- Tested across 11 key counts: 1, 16, 31, 32, 33, 64, 127, 128, 256, 512, 1024.
- Bit-exact parity: **100% bit-exact across all 11 key counts** against baseline `encode_decode_single_pass`.
- Sabotage verification: Sabotaged candidate (`acc_lo += 999.0f * ...`) failed cleanly with panic `Mismatch at key_count 64, index 0`.

### 3. Empirical GPU Benchmark Results (M4 Pro Hardware, Projected 50 Sliding Layers)
| key_count | Split + Combine | Old Single-Pass | Query-Head Candidate | Speedup (Cand vs Split) |
|---|---|---|---|---|
| **64** | 5.669 ms | 5.319 ms | **4.862 ms** | **1.17x (WIN)** |
| **256** | **5.956 ms** | 19.406 ms | 17.540 ms | 0.34x (slower) |
| **512** | **6.671 ms** | 38.344 ms | 34.735 ms | 0.19x (slower) |
| **1024** | **3.615 ms** | 30.215 ms | 29.644 ms | 0.12x (8.2x slower) |

### 4. GPU Architecture Analysis & Occupancy Invariant
- Why single-pass collapses at > 64 keys:
  - Query-head single pass launches 32 threadgroups of 32 threads = 1,024 threads total.
  - Across the 20 cores of M4 Pro (which can host >20,000 active threads), 1,024 threads represents **< 5% GPU hardware occupancy**.
  - Without sufficient active threadgroups, the memory execution pipeline cannot hide DRAM/L2 cache latency during the sequential 1,024-key inner loop.
  - In contrast, `encode_online_attention_split` at 1024 keys launches 16 splits × 16 KV heads = 256 workgroups of 64 threads = **16,384 active threads**, completely saturating GPU compute and memory pipelines. It completes in **3.615 ms** total across all 50 layers (~0.07 ms/layer).
- **Conclusion:** Capping single pass at 64 keys (`ATTENTION_SINGLE_PASS_MAX_KEYS = 64`) is the physically optimal schedule on M4 Pro. At 1024 keys, split-combine is already taking only 3.6 ms total. Attention is not the primary bottleneck for the 18 tok/s gap.

## 2026-10-17: T4 GEMV Inner Loops & Dispatch Routing Optimization

### 1. O-Projection Split-K 4x Promotion (WIN)
- **Problem:** At $K=8192, N=5376$ (50 sliding window layers), `linear_gemv_ishizuki_k3_colmajor_2col_sk2` launched only 168 threadgroups per split (336 threadgroups total). Across 20 cores, this left GPU execution pipelines starving, achieving only **113.5 GB/s** (6.96 ms across 60 layers).
- **Solution:** Promoted `use_sk4` by default (`!env_flag("KAPLUMBA_NO_O_SK4")`).
- **Results:**
  - Microbenchmark (`gemv_bandwidth.rs`): Bandwidth jumped from 113.5 GB/s to **181.1 GB/s (+59.6% speedup)**.
  - End-to-end decode: `o_proj` dropped from 6.96 ms to **6.06 ms**, saving **~0.90 ms** per token on GPU clock and **~3.7 ms** on step span latency.
  - Bit-exact parity: Verified 100% bit-exact across all elements in `live_kernel_bit_exact.rs`.

### 2. QKV Projection Routing: Fused3 2-Col vs Split-K (EVALUATED & CONFIRMED)
- **Investigation:** Evaluated `linear_gemv_ishizuki_k3_fused3_sk2` (split-K) vs `linear_gemv_ishizuki_k3_fused3_2col` (non-split-K).
- **Results:**
  - `fused3_sk2` achieved 9.207 ms, while `fused3_2col` achieved **8.584 ms** (saving **0.623 ms/tok**).
  - Reason: `fused3_sk2` writes intermediate partial floats to DRAM and requires a second kernel dispatch (`finalize_simd3_sk2`), costing 60 extra dispatches and 1.54 MB DRAM round-trip per token. `fused3_2col` computes 32 outputs per threadgroup and directly streams raw outputs, reducing overhead.
  - Maintained `fused3_2col` as default.

### 3. Gate/Up Projection: co-GELU Fusion Evaluation (EVALUATED & REJECTED)
- **Hypothesis:** Fusing Gate + Up + GeLU + Hadamard transform into a single dispatch (`linear_gemv_ishizuki_k3_fused2_co_gelu`) would eliminate 60 `finalize_gated_gelu` dispatches and 172 KiB/layer DRAM traffic.
- **Empirical Measurement:**
  - Baseline `fused2_2col` + `finalize_gated_gelu`: **24.989 ms** (208.1 GB/s).
  - Candidate `fused2_co_gelu`: **27.686 ms** (187.8 GB/s) — **+2.70 ms SLOWER (-10.8%)**.
- **Root Cause:**
  - `fused2_2col` splits the K-loop across 8 SIMD groups in each threadgroup (`step = SG * 2 = 16`), launching 1,344 threadgroups (67 threadgroups per core).
  - `fused2_co_gelu` has each threadgroup iterate through all 336 K-tiles sequentially (`step = 2u`) with only 168 threadgroups total. Without SIMD K-splitting, register pressure and L1 contention choke the inner loop.
- **Decision:** Kept `fused2_co_gelu` opt-in under `KAPLUMBA_FUSED_MLP`. Production retains `fused2_2col`.

### 4. Gate/Up Projection Split-K=2 (`fused2_2col_sk2`) (EVALUATED & CONFIRMED ARCHITECTURAL BOUNDARY)
- **Hypothesis:** Doubling threadgroups on Gate/Up from 1,344 to 2,688 (134.4 TG/core) via Split-K=2 with 2-column register sharing (`linear_gemv_ishizuki_k3_fused2_2col_sk2`) would increase memory-level parallelism (MLP) and boost Gate/Up bandwidth from ~205 GB/s closer to wire ceiling (~240 GB/s).
- **Implementation & Verification:**
  - Implemented `linear_gemv_ishizuki_k3_fused2_2col_sk2` with dual accumulators (`acc_a`, `acc_b`) and 8 concurrent quad-word device loads.
  - Fail-first sabotage verified (`the_fused2_2col_sk2_can_fail` panicked cleanly on sabotage).
  - Parity verified 100% bit-exact against reference across all shapes in `fused_bit_exact.rs`.
- **Isolated Microbenchmark (`gemv_bandwidth.rs`):**
  - Baseline `fused2_2col` (1,344 TG): **42.14 ms** (123.5 GB/s).
  - Candidate `fused2_2col_sk2` (2,688 TG): **28.24 ms** (184.2 GB/s) — **+49.1% bandwidth speedup, 13.9 ms reduction in isolated GEMV**.
- **End-to-End Real Model Evaluation:**
  - Baseline `fused2_2col` decode: **15.731 tok/s** (`gate_up_gelu`: 25.59 ms).
  - Candidate `fused2_2col_sk2` decode (`KAPLUMBA_FUSED2_SK2=1`): **15.527 tok/s** (`gate_up_gelu`: 26.33 ms).
- **Architectural Analysis & Root Cause:**
  - In isolation, splitting K=2 speeds up raw streaming by saturating GPU queues.
  - However, in end-to-end execution, Split-K requires writing partial sums to DRAM (`raw_gate` and `raw_up`, 344 KiB total per layer) and then reading them back in `finalize_gated_gelu_and_down_input_sk2` (another 344 KiB read per layer). This adds 60 extra dispatches and 41.3 MB of DRAM round-trip per token step.
  - The DRAM bandwidth and command-encoder round-trip penalty offsets the isolated kernel gain.
- **Decision:**
  - Preserved `fused2_2col_sk2` behind `KAPLUMBA_FUSED2_SK2=1` and `KAPLUMBA_USE_SK=1` flag.
  - Non-split `fused2_2col` remains the default production route.

