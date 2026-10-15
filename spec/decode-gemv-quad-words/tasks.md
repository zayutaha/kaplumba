# Tasks: Bit-Exact Quad-Shuffle Word Sharing for Decode GEMV Projections

- [x] **T1 — Implement indexed quad-shuffle word sharing in `linear_gemv_ishizuki_k3_colmajor_1col_sk2`.**
  - Files: `crates/kernels/src/linear_repacked.metal`, `crates/engine/tests/fused_down_quad_words.rs`.
  - Intent: Reduce memory instruction issue pressure in `linear_gemv_ishizuki_k3_colmajor_1col_sk2` (which executes `down_proj` and `o_proj` in decode) by implementing 4-lane `quad_shuffle` word sharing in the paired unrolled loop.
  - Testing: Write `crates/engine/tests/fused_down_quad_words.rs` comparing raw FP32 split partials against the frozen pre-change kernel across $K=1024$ (paired unroll), $K=1056$ (paired unroll + trailing), $K=5376$ (`o_proj`), and $K=21504$ (`down_proj`). Execute dual-loop sabotage:
    1. Sabotage `quad_target = 0u` in paired unroll loop; verify failure on $K=1024, 1056, 5376, 21504$.
    2. Sabotage trailing loop; verify failure on $K=1056$.
    3. Revert sabotage; confirm 0 differing bits across all tests. Commit. (Completed)

- [x] **T2 — Implement indexed quad-shuffle word sharing in `linear_gemv_ishizuki_k3_fused3_sk2` preserving scalar decoder.**
  - Files: `crates/kernels/src/linear_repacked.metal`, `crates/engine/tests/fused_qkv_quad_words.rs`.
  - Intent: Implement 4-lane `quad_shuffle` word sharing in `linear_gemv_ishizuki_k3_fused3_sk2` (`qkv_proj` across 50 layers), strictly preserving `extract_v_mcg_32_scalar` without substituting vector helpers per `spec/alu-decode-tgs-audit/implementation_notes.md:343`.
  - Testing: Write `crates/engine/tests/fused_qkv_quad_words.rs` comparing raw FP32 split partials against the frozen pre-change kernel across $K=1024, 1056, 5376$. Execute unroll sabotage (`quad_target = 0u`) and trailing loop sabotage. Confirm fail-first errors. Revert sabotage; confirm 0 differing bits. Commit. (Completed)

- [x] **T3 — End-to-end uninstrumented A/B acceptance benchmarking and parity audit.**
  - Files: `spec/decode-gemv-quad-words/implementation_notes.md`.
  - Intent: Execute at least 5 alternating uninstrumented A/B pairs under `--chat` and CLI decode across named short (~30 tokens) and long (4k / 16k) contexts under greedy and fixed-seed chat sampling. Verify:
    1. Token-for-token parity (0 divergent token IDs).
    2. Zero swap growth (`sysctl vm.swapusage`).
    3. End-to-end throughput gain exceeds measured A/A noise. Record medians and commit. (Completed)
