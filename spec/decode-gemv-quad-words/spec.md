# Spec: Bit-Exact Quad-Shuffle Word Sharing for Decode GEMV Projections

## 1. Goal

Improve single-model autoregressive decode throughput on Apple M4 Pro (20 GPU cores, 24 GiB unified RAM) by reducing memory instruction issue pressure in rate-3 GEMV decode projections (`down_proj`, `o_proj`, and `qkv_proj`) via 4-lane indexed quad-shuffle word sharing, while maintaining **100.0000% mathematical bit-exactness** and zero quality loss.

---

## 2. Non-goals & Invariants

- **Strict zero quality loss:** Every candidate kernel must produce 100% bit-exact floating-point outputs matching the frozen scalar baseline across all output elements and raw split partials (`assert_eq!(diff, 0)`).
- **Preserve QKV's scalar decoder:** `linear_gemv_ishizuki_k3_fused3_sk2` must retain `extract_v_mcg_32_scalar` and its exact arithmetic. Do not substitute vector helpers (`extract_v_mcg_32`), which previously introduced raw FP32 discrepancies (`spec/alu-decode-tgs-audit/implementation_notes.md:343`).
- **No vocabulary restriction:** The entire 262,144 token vocabulary is projected and eligible for sampling.
- **No speculative decoding or drafters:** Pure single-model dense autoregression.
- **No KV cache quantization:** FP16/BF16 key-value representation remains unaltered.
- **No weight modifications or re-quantization:** Operates directly on the existing `Gxma-repacked` EXL3 ~3.0 bpw weights.
- **No reordered floating-point reductions:** Multiply-accumulate order and SIMD reduction sequences remain identical to avoid FMA reassociation drift.
- **GPU exclusivity:** Execution adheres strictly to `scripts/gpuq try -- <cmd>`.

---

## 3. Requirements

1. **R1 (Bit-Exact `down_proj` and `o_proj` Quad Sharing):**
   Implement 4-lane indexed quad-shuffle word sharing in `linear_gemv_ishizuki_k3_colmajor_1col_sk2` (which executes `down_proj` and `o_proj` in decode). Each lane loads 1 word per tile instead of 2 in the paired unrolled loop, sharing adjacent words via `quad_shuffle`.
2. **R2 (Bit-Exact `qkv_proj` Quad Sharing with Scalar Decoder):**
   Implement 4-lane indexed quad-shuffle word sharing in `linear_gemv_ishizuki_k3_fused3_sk2` (which executes `qkv_proj` across all 50 sliding-window layers in decode). The words unpacked across the quad must feed `extract_v_mcg_32_scalar` unchanged.
3. **R3 (Comprehensive Test Dimensions & Dual-Loop Sabotage):**
   Unit tests must exercise valid paired unroll dimensions ($K=1024$), mixed paired + trailing dimensions ($K=1056$), and actual model dimensions ($K=5376$ for `o_proj`/`qkv_proj`, $K=21504$ for `down_proj`). Both the unrolled paired loop and trailing loop must be verified with branch-specific sabotage tests. Compare every raw FP32 split partial directly against the frozen pre-change baseline.
4. **R4 (Instruction Pressure & GPR Measurement):**
   The technical justification is reduced memory instruction issue pressure (alleviating load/store pipeline stalls, per Apple WWDC 2016 session 606), not halved DRAM bandwidth. Register usage and occupancy must be explicitly measured.
5. **R5 (End-to-End Ordinary Decode Acceptance):**
   Acceptance cannot rely on isolated kernel phase profiling. Retaining each kernel change requires demonstrating a statistically significant throughput improvement in alternating uninstrumented A/B runs (at least 5 pairs) on named short (~30 tokens) and long (4k / 16k) contexts, with fixed sampler seeds and token-for-token parity.
6. **R6 (Zero Swap Guarantee):**
   Full-model execution must maintain zero swap growth (`sysctl vm.swapusage`).

---

## 4. Acceptance Criteria

1. **AC1 (Raw FP32 Split Partial Identity):** Unit tests compare every raw FP32 split partial (before reduction) and finalized output against the frozen baseline, confirming 0 differing bits across $K=1024, 1056, 5376, 21504$.
2. **AC2 (Dual-Loop Sabotage Verification):**
   - Paired unroll loop sabotage (e.g. `quad_target = 0u`) fails diagnostically on $K=1024$ and production dimensions.
   - Trailing loop sabotage fails diagnostically on $K=1056$.
   - Reverting sabotage restores clean passes.
3. **AC3 (End-to-End Decode Gain Exceeding Noise):** In at least 5 alternating uninstrumented A/B pairs under `--chat` and CLI decode on named short (~30 tokens) and extended (4k / 16k) contexts, median decode throughput shows a positive delta exceeding measured A/A noise.
4. **AC4 (Token-for-Token Parity):** All generated token IDs in paired runs under greedy and fixed-seed chat sampling match the reference exactly.
5. **AC5 (Zero Swap):** `sysctl vm.swapusage` reports 0 bytes swap growth before and after all benchmark executions.

---

## 5. Open Questions

*(None — all four requirements and review constraints have been incorporated).*
