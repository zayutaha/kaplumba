# Specification: FFN Gate-Up GEMV & GELU Activation Fusion for Decode

## 1. Goal

Implement a unified, co-located Metal GEMV kernel `linear_gemv_ishizuki_k3_fused2_co_gelu` for the rate-3 EXL3 decode FFN block that simultaneously projects `gate_proj` and `up_proj`, reduces both projections in threadgroup memory, applies output signs, evaluates `gelu_tanh` activation ($\text{gelu}(g) \times u$), applies `down_proj` input signs, and writes directly into the pre-transformed `down_proj` input buffer in a single kernel dispatch per layer, completely eliminating the intermediate DRAM round-trip for raw gate/up activations and cutting 60 separate finalizer kernel dispatches per decode step to achieve a $\ge +3.0\text{ tok/s}$ decode throughput improvement on Apple M4 Pro with strictly zero quality loss.

---

## 2. Non-Goals & Restrictions

1. **Strictly Zero Quality Loss:**
   - No approximation of `gelu_tanh`. The arithmetic must evaluate `gelu_tanh_value(float)` in FP32 identically to `crates/kernels/src/linear.metal:1310`.
   - Output values in the `down_proj` input buffer must match the output of the pre-change multi-dispatch pipeline bit-for-bit (0 differing bits in raw FP16 values).
2. **No Vocabulary Restriction:**
   - Complete 262,144-token vocabulary must remain intact.
3. **No KV Cache Quantization:**
   - SWA and full KV caches remain unquantized FP16.
4. **Hardware-Specific Target:**
   - Apple M4 Pro (20 GPU cores, 273 GB/s peak bandwidth, 24 GiB unified RAM).
5. **No Memory Growth:**
   - Zero swap usage growth (`sysctl vm.swapusage`). Intermediate buffers `raw_gate` and `raw_up` in scratch memory are bypassed on this path.

---

## 3. Requirements

1. **R1 — Unified Co-located Fused GEMV Kernel:**
   - Implement `linear_gemv_ishizuki_k3_fused2_co_gelu` in `crates/kernels/src/linear_repacked.metal`.
   - Each threadgroup computes 2 tiles of Gate (32 output channels) and 2 tiles of Up (32 output channels).
   - In-register SIMD shuffle reductions sum partial dot products within each simdgroup.
   - Cross-simdgroup reduction sums the 8 simdgroups in threadgroup memory `red[4][8][16]`.
   - The epilogue applies `gate_out_signs` and `up_out_signs`, evaluates `gelu_tanh_value(g) * u`, applies `down_input_signs`, and writes directly to `down_transformed` in FP16.

2. **R2 — Quad-Shuffle Word Sharing:**
   - The inner unrolled K-loops must use 4-lane `load_indexed_quad_words` via Metal `quad_shuffle` for both the Gate columns and Up columns, streaming 24-word EXL3 rings with 50% fewer DRAM word load instructions issued.

3. **R3 — Single-Split Co-located Occupancy ($SK=1$):**
   - At Gemma 4's intermediate dimension ($N = 21504$), $N / 32 = 672$ threadgroups are dispatched.
   - On 20 GPU cores, 672 threadgroups provide 33.6 threadgroups per core, achieving 100% execution unit occupancy without requiring Split-K partial buffers or inter-threadgroup atomic coordination.

4. **R4 — Host & Engine Pipeline Integration:**
   - Add `encode_gemv_fused2_mlp_co_gelu` to `kaplumba-kernels::linear::LinearKernels`.
   - Update `crates/engine/src/model.rs` so that when `decode == true`, `gate_up_share_input_signs == true`, and `permutation_mode == 1`, `encode_gemv_fused2_mlp_co_gelu` is invoked directly, completely eliminating the dispatch of `finalize_gated_gelu_and_down_input_pipeline`.
   - Retain the un-fused multi-dispatch path as a validated bit-exact fallback controlled by `KAPLUMBA_NO_FUSED_MLP=1`.

5. **R5 — Bit-Exact Unit Test Harness & Sabotage Verification:**
   - Write `crates/engine/tests/fused_mlp_co_gelu.rs` comparing the fused kernel's final `down_proj` input buffer against the frozen multi-dispatch baseline across valid shapes ($K=5376, N=21504$, plus smaller valid test shapes $K=1024, N=256$).
   - Execute dual-branch sabotage:
     1. Unroll loop sabotage: verify failure across all tested dimensions.
     2. GELU epilogue sabotage: verify failure specifically on activation outputs.
     3. Revert sabotage: verify 0 differing bits out of all output elements.

---

## 4. Acceptance Criteria

1. **Throughput Boost:**
   - Autoregressive decode throughput on `Gxma-repacked` must improve by **$\ge +3.0\text{ tok/s}$** (moving from baseline ~15.0 tok/s to **$\ge 18.0\text{ tok/s}$**) measured over at least 5 alternating uninstrumented A/B runs.
2. **Quality & Output Parity:**
   - 100% token-for-token identity across short (~30 tokens) and long (128+ tokens) generations under greedy and fixed-seed settings.
3. **Zero Swap Growth:**
   - `sysctl vm.swapusage` must verify 0 bytes of swap increase.
4. **Clean Test Suite:**
   - All tests in `crates/engine/tests/` (including `fused_down_quad_words`, `fused_qkv_quad_words`, and `fused_mlp_co_gelu`) pass cleanly.

---

## 5. Open Questions

*(None — resolved during clarification interview.)*
