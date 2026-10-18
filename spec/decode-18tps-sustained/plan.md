# Technical Plan: Sustained 18.0+ tok/s Decode on Gemma 4 31B

## 1. Architecture & Strategy
To reach $\ge 18.0\text{ tok/s}$ ($\le 55.55\text{ ms/token}$) from the current measured hardware profile ($66.14\text{ ms}$ GPU own-time), we must eliminate **$10.59\text{ ms}$** of GPU execution time per token:

```
[Current Hardware Profile: 66.14 ms GPU Own-Time]
├── gate_up_gelu (fused2_2col): 26.90 ms (193 GB/s) ────> Target: 22.80 ms (-4.10 ms via ALU instruction interleaving)
├── down_proj (sk2_interleaved): 13.73 ms (189 GB/s) ───> SK4 A/B: 13.72-13.76 ms; retain SK2
├── qkv_proj (fused3_2col): 9.03 ms (183 GB/s) ─────────> Target: 7.70 ms (-1.33 ms via 4-tile unroll pipeline)
├── o_proj (sk4_2col): 6.63 ms (165 GB/s) ──────────────> Target: 5.60 ms (-1.03 ms via wave balancing)
├── qk_proj (10 full-attn layers): 2.03 ms (122 GB/s) ──> 1col grid A/B: 2.06 ms; retain 2col
├── head/gemv: 4.05 ms (262 GB/s, 96% peak bus) ────────> Optimal (retained)
└── decode attention & auxiliary: 3.76 ms ──────────────> Optimal (retained)
Original task estimates no longer sum to the target after T6b's negative result. Find and measure replacement savings before claiming the <= 54.8 ms GPU target.
```

## 2. File & Module Touchpoints
1. `crates/kernels/src/linear_repacked.metal`:
   - `linear_gemv_ishizuki_k3_fused2_2col`: Interleave independent integer shift/mask/multiplication operations across 4 unpacked tiles (`qw0` and `qx0`). Hoist loop-invariant calculations. Keep thread register pressure strictly below 32 registers to ensure 16 threadgroups per core.
   - `linear_gemv_ishizuki_k3_fused3_2col`: Promote 4-tile unroll integer pipeline for QKV.
2. `crates/kernels/src/linear.metal`:
   - Implement `finalize_post_ffn_and_next_input_norm_qkv_multi_transform_sk4` to support Down-proj Split-K=4 without losing cross-layer fusion.
3. `crates/kernels/src/linear.rs`:
   - Register SK4 cross-layer pipeline and wire into `LinearKernels`.
   - Update `down_proj` dispatch logic to route SK4 into cross-layer fusion.
   - Audit QK-proj dispatch for full attention layers before changing the grid; current two-column path already launches 576 threadgroups.
4. `crates/engine/src/model.rs`:
   - Route `down_proj` to SK4 cross-layer fusion when `!env_flag("KAPLUMBA_NO_DOWN_SK4")`.
5. `crates/engine/tests/`:
   - `cross_layer_multi_transform_bit_exact.rs`: Cover SK4 cross-layer parity and fail-first defect check.
   - `fused_mlp_quad_words.rs` and `fused_bit_exact.rs`: Parity and sabotage checks for inner loop ALU optimizations.

## 3. Sequencing & Dependencies
- **Task 4b**: Vectorize `fused_mlp_1col` and eliminate full attention finalizer copy (Completed: `d85061dd`).
- **Task 4c**: Evaluate in-threadgroup Gate+Up paired GEMV and record negative result on non-contiguous weight streaming (Completed).
- **Task 6a**: Down-projection Split-K=4 cross-layer multi-transform kernel and opt-in routing. Implement this first while available memory is below the 14 GiB model-load threshold; its local Metal tests do not load the model.
- **Task 6b**: Corrected the model's cross-layer eligibility guard and repeated model A/B. Fused SK4 and SK2 both measured about 14.59 tok/s over 256 sampled tokens, so SK2 remains the production split count.
- **Task 6c**: Update the existing independent split-count dispatch probe for SK4 eligibility and sabotage the guard to verify that the probe can fail.
- **Task 5a**: Repair the source-derived Gate/Up parity harness after vectorized quad-word loading changed its source anchors.
- **Task 5b**: Gate/Up `fused2_2col` ALU interleaving evaluated and rejected: measured gain was within noise, so the original −3.5 to −4.5 ms estimate is unavailable.
- **Task 7**: Audited QKV's already-present four-tile two-trip loop and tested O-projection SK4 threadgroup ordering. Exact candidate showed only a small, noisy isolated gain; production routing remains unchanged.
- **Task 8**: Default full-attention QK already launches 576 groups; the existing 1152-group one-column option measured ~0.024 ms/token slower. No QK routing change.
- **Task 9**: Full End-to-End Acceptance Verification at $\ge 18.0\text{ tok/s}$.

## 4. Risks & Fallbacks
- **Risk**: Overlapping 4 tiles in `fused2_2col` increases register pressure past 32 registers, reducing threadgroup occupancy from 16 to 8 per core.
  - *Outcome*: Current-vectorized Gate/Up and Up/Gate decode interleaving gave a noise-level microbenchmark result. Production kernel retained.
- **Risk**: Split-K=4 on Down-proj increases intermediate partial buffer traffic that offsets compute gains.
  - *Outcome*: The first runs used standalone SK4 because `cross_layer_fusion_applies` excluded SK4. Corrected routing, verified fused dispatch reachability, and repeated 256-token sampled A/B; fused SK4 did not improve sustained throughput.

## 5. Requirement Mapping
- Requirement 1 (sustained throughput): T5b, T6b, T7, T8, T9.
- Requirement 2 (sampling configuration): T9.
- Requirement 3 (attention scaling): T3 and T9.
- Requirement 4 (Gate/Up GEMV latency): T5a, T5b, and T9.
- Requirement 5 (auxiliary fusion): T4b, T6a, T6b, T6c, and T9.
