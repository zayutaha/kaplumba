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

- [ ] **T3 — End-to-end uninstrumented A/B acceptance benchmarking and parity audit.**
  - Files: `spec/fused-gate-up-gelu-mlp/implementation_notes.md`.
  - Intent: Execute at least 5 alternating uninstrumented A/B pairs on `Gxma-repacked` under CLI and `--chat` decode across short and long contexts. Verify:
    1. Measured throughput gain $\ge +3.0\text{ tok/s}$.
    2. Token-for-token parity (0 divergent token IDs).
    3. Zero swap growth (`sysctl vm.swapusage`).
    4. Record final numbers in `implementation_notes.md` and commit.
