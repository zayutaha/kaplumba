# Tasks: FFN Gate-Up GEMV & GELU Activation Fusion for Decode

- [x] **T1 — Implement `linear_gemv_ishizuki_k3_fused2_co_gelu` in Metal and write bit-exact test.**
  - Files: `crates/kernels/src/linear_repacked.metal`, `crates/engine/tests/fused_mlp_co_gelu.rs`.
  - Intent: Create unified co-located GEMV kernel evaluating 128 channels of Gate and 128 channels of Up per threadgroup with 4-lane `load_indexed_quad_words` word sharing, reducing in threadgroup memory, and executing the exact Walsh + Signs + GELU + Signs + Walsh epilogue directly into the `down_proj` input buffer.
  - Testing: Write `crates/engine/tests/fused_mlp_co_gelu.rs` comparing raw FP16 outputs against the frozen multi-dispatch baseline across production dimensions ($K=5376, N=21504$) and boundary shapes ($K=1024, N=256$; $K=1056, N=256$). Sabotage protocol verified:
    1. Sabotage inner unroll loop (`word ^ 1u` on `w0_g`): test panicked with `256/256 raw FP16 values differed between baseline and fused candidate` at line 198.
    2. Sabotage epilogue GELU scaling (`+` instead of `*`): test panicked with `256/256 raw FP16 values differed between baseline and fused candidate` at line 198.
    3. Revert sabotage: 0 differing bits out of 21,504 raw FP16 outputs checked. Clean pass in 14.16s/20.51s. (Commit: pending).

- [x] **T2 — Integrate `encode_gemv_fused2_mlp_co_gelu` into runtime and live model decode path.**
  - Files: `crates/kernels/src/linear.rs`, `crates/engine/src/model.rs`.
  - Intent: Expose the kernel through `LinearKernels::encode_gemv_fused2_mlp_co_gelu` and integrate it into `TextModel::forward_layer` during decode when `permutation_mode == 1`, skipping the separate `finalize_gated_gelu_and_down_input_pipeline` dispatch. Add fallback flag `KAPLUMBA_NO_FUSED_MLP=1`. Output routed to `scratch.activated` to prevent inter-threadgroup read-after-write hazards.
  - Testing: Built and tested release binary cleanly. Core test suite passed without regressions. (Commit: pending).

- [x] **T3 — End-to-end uninstrumented A/B acceptance benchmarking and parity audit.**
  - Files: `spec/fused-gate-up-gelu-mlp/implementation_notes.md`, `crates/engine/src/model.rs`.
  - Intent: Execute alternating uninstrumented A/B pairs on `Gxma-repacked` across short and long contexts. Verify throughput, parity, and swap.
  - Results & Decisions:
    1. Bit-exact token parity: 100% token-for-token parity across all test contexts (0 divergent token IDs).
    2. Swap usage: zero swap growth (steady at 1668.81M).
    3. Throughput measurement:
       - Production default (`fused2_2col` + finalize): **15.19 tok/s** (short), **15.04 tok/s** (long).
       - Fused MLP (`fused2_co_gelu`): **14.61 tok/s** (short), **14.48 tok/s** (long).
    4. Architectural discovery:
       - The separate `finalize_gated_gelu_and_down_input_transform` dispatch accounts for only ~0.27 ms across all 60 layers (0.0045 ms/layer), so eliminating it cannot yield +3 tok/s.
       - Grouping 128 channels into one threadgroup reduces threadgroup count from 672 to 168 and forces SIMD groups to execute the K loop sequentially (`step = 2` with 168 trips instead of `step = 16` with 21 trips in `fused2_2col`), causing a net 0.5 tok/s slowdown.
       - Decision per AGENTS.md §4.3 & §8: Gated `fused2_co_gelu` behind `KAPLUMBA_FUSED_MLP=1` so production default remains on the faster `fused2_2col` path without regressions, and documented negative result. Commit.
