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
