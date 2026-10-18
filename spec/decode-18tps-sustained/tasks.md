# Tasks: Sustained 18.0+ tok/s Decode on Gemma 4 31B

- [x] **T1 — Re-profile post-T119 baseline across context depths.**
  - **Files:** `spec/decode-18tps-sustained/evidence/profile_baseline.txt`, `implementation_notes.md`.
  - **Intent:** Run per-kernel GPU profiler (`KAPLUMBA_GPU_PROFILE=1`) on the post-T119 engine across 0 ctx, 512 ctx, 2048 ctx, and 4096 ctx to record exact per-kernel timings and confirm current bottlenecks.
  - **Check/result:** Verified on real M4 Pro hardware. Total GPU own-time: 61.739 ms per token (GEMVs 58.075 ms, Non-GEMVs 3.664 ms). Gate/Up GEMV is 24.885 ms (40.3% of GPU time). Evidence saved in `spec/decode-18tps-sustained/evidence/profile_baseline.txt`.

- [x] **T2 — Prototype and evaluate exact MCG state lookup table in Gate/Up GEMV.**
  - **Files:** `crates/engine/tests/mcg_lookup_bit_exact.rs`, `spec/decode-18tps-sustained/implementation_notes.md`.
  - **Intent:** Implement a 128 KiB L1/L2 resident table mapping 16-bit code words to exact decoded MCG values, eliminating the AGX Integer+Complex multiply stall (`c0 * 0xCBAC1FEDu`).
  - **Check/result:** EVALUATED & REJECTED. Isolated A/B microbenchmark on M4 Pro: Baseline MCG math ran at 0.182 ms (119.32 GB/s), while 128 KiB LUT candidate ran at 0.975 ms (22.22 GB/s) — **0.794 ms slower (-436.9%)**. Reason: 8 non-coalesced indirect gather loads per lane across 32 threads in each SIMD group cause severe L1 bank conflicts and memory latency serialization. Production code left untouched.

- [x] **T3 — Implement Query-Head Single-Pass Attention for sliding window up to 4,096 keys.**
  - **Files:** `crates/engine/tests/query_head_attention_bit_exact.rs`, `spec/decode-18tps-sustained/implementation_notes.md`.
  - **Intent:** Replace split partials and combine dispatches with a single-pass kernel launching 32 query-head threadgroups for sliding attention across keys $65 \le \text{keys} \le 4096$.
  - **Check/result:** EVALUATED & CONFIRMED BOUNDARY: Bit-exact parity verified 100% across all 11 key counts; fail-first sabotage test passed (panicked on index 0). Empirical benchmark on M4 Pro: at 64 keys single-pass wins (4.86 ms vs 5.67 ms, 1.17x), but at 256 keys single-pass loses (17.54 ms vs 5.96 ms, 0.34x) and at 1024 keys single-pass collapses (29.64 ms vs 3.62 ms, 0.12x, 8.2x slower!). Reason: 32 threadgroups yields only 1,024 threads total (<5% GPU occupancy), starving the M4 Pro memory latency pipeline compared to 256 workgroups (16,384 threads) in split attention. Retained split-combine for keys > 64 as optimal.

- [x] **T4 — Optimize QKV and O-projection inner loops.**
  - **Files:** `crates/engine/src/model.rs`, `crates/kernels/src/linear.rs`, `crates/engine/tests/fused_mlp_co_gelu.rs`, `spec/decode-18tps-sustained/implementation_notes.md`.
  - **Intent:** Address register pressure and memory tile alignment in GEMV projections, specifically evaluating SK4 on `o_proj`, dispatch routing for QKV, and co-GELU fusion on Gate/Up.
  - **Check/result:** COMPLETED:
    1. `o_proj`: Promoted `use_sk4` (`!env_flag("KAPLUMBA_NO_O_SK4")`) for $K=8192$. Isolated bandwidth jumped from 113.5 GB/s to 181.1 GB/s (+59.6%), saving ~3.7 ms per token across 60 layers.
    2. `qkv_proj`: Non-split-K `linear_gemv_ishizuki_k3_fused3_2col` retained as default (8.58 ms vs 9.20 ms for split-K `fused3_sk2`), eliminating intermediate partial buffer DRAM traffic and second-pass finalize dispatches.
    3. `gate_up_gelu`: Empirically evaluated `linear_gemv_ishizuki_k3_fused2_co_gelu` against production `fused2_2col`. `fused2_co_gelu` ran at 27.68 ms vs 24.98 ms for `fused2_2col` (-10.8% slower due to lack of SIMD K-splitting), so `fused2_2col` retained as production path.
    4. `gate_up_sk2`: Implemented `linear_gemv_ishizuki_k3_fused2_2col_sk2`. Isolated microbenchmark showed +49.1% bandwidth boost (123.5 -> 184.2 GB/s), but end-to-end model decode ran slightly slower (15.53 tok/s vs 15.73 tok/s) due to Split-K DRAM round-trip (41.3 MB/tok). Retained non-split `fused2_2col` as default, kept SK2 behind `KAPLUMBA_FUSED2_SK2`.
    5. Bit-exact parity verified 100% across all live kernels (`live_kernel_bit_exact`, `fused_bit_exact`, `forward_buffer_parity`, `fused_mlp_co_gelu`, `fused_qkv_quad_words`).
    6. Sabotage verification: Confirmed via `the_fused2_2col_sk2_can_fail`, `fused2_co_gelu_fails_on_sabotage`, and `fused3_sk2_sg4_virtual8_matches_partials_and_detects_bad_word`.

- [x] **T4b — Vectorize `fused_mlp_1col` and eliminate full attention finalizer copy.** Commit: `d85061dd`.
  - **Files:** `crates/kernels/src/linear.metal`, `crates/kernels/src/linear.rs`, `crates/kernels/src/linear_repacked.metal`, `crates/engine/src/model.rs`, `crates/engine/tests/fused_bit_exact.rs`.
  - **Intent:** Vectorize `linear_gemv_ishizuki_k3_fused_mlp_1col` using `make_indexed_quad_words4`, paired `half2` vector loads, and hardware `dot(float4, float4)`. Implement `linear_finalize_simd2_sk2_dual_v` in `linear.metal` and wire as `encode_gemv_fused2_qk_v` in `model.rs` to eliminate redundant intermediate copy dispatches and DRAM round-trips for full-attention layers.
  - **Check/result:** Parity verified across all shapes in `fused_bit_exact.rs`. Defect sabotage test `the_finalize_simd2_sk2_dual_v_can_fail` panicked cleanly on sabotage. All 12/12 tests in `fused_bit_exact` passed.

- [x] **T4c — Evaluate in-threadgroup Gate+Up paired GEMV (`fused_mlp_1col_sk2`).**
  - **Files:** `crates/kernels/src/linear_repacked.metal`, `crates/kernels/src/linear.rs`, `implementation_notes.md`.
  - **Intent:** Test pairing 1 column of Gate and 1 column of Up in each threadgroup to share activation vector loads in registers.
  - **Check/result:** EVALUATED & REJECTED. Measured 14.716 tok/s vs 15.121 tok/s for baseline `fused2_2col_sk2`. Discovered crucial memory contention invariant: streaming from two disjoint weight buffers separated by hundreds of megabytes in the same threadgroup causes memory controller channel thrashing and cache line eviction. Preserved baseline contiguous-buffer streaming.

- [ ] **T5 — Gate/Up ALU integer issue interleaving and live register pressure optimization.**
  - **Files:** `crates/kernels/src/linear_repacked.metal`, `crates/engine/tests/fused_mlp_quad_words.rs`, `implementation_notes.md`.
  - **Intent:** In `linear_gemv_ishizuki_k3_fused2_2col` (taking 26.90 ms, 40.7% of GPU time), interleave independent integer shift, mask, and multiply ALU operations across the 4 unpacked tiles (`qw0` and `qx0`). Eliminate redundant pointer math in the inner K loop. Restrict live registers strictly below 32 registers/thread to guarantee 16 active threadgroups per M4 Pro GPU core.
  - **Target:** Save ~3.5 – 4.5 ms on Gate/Up GEMV (bring down to $\le 22.8\text{ ms}$).
  - **Test:** Parity against independent oracle across production shapes; fail-first defect sabotage test; GPU profiler verification via `scripts/gpuq try --`.

- [ ] **T6 — Down-projection Split-K=4 with cross-layer multi-transform fusion.**
  - **Files:** `crates/kernels/src/linear.metal`, `crates/kernels/src/linear.rs`, `crates/engine/src/model.rs`, `crates/engine/tests/cross_layer_multi_transform_bit_exact.rs`.
  - **Intent:** Enable Split-K=4 on `down_proj` ($K=21504, N=5376$) which reached 155.5 GB/s vs 136.4 GB/s for SK2 in `gemv_bandwidth.rs`. Implement `finalize_post_ffn_and_next_input_norm_qkv_multi_transform_sk4` to eliminate the scratch buffer hazard and prevent falling back to separate non-fused norm dispatches.
  - **Target:** Save ~2.0 – 2.5 ms on Down projection (bring down from 13.73 ms to $\le 11.5\text{ ms}$).
  - **Test:** Bit-exact parity in `cross_layer_multi_transform_bit_exact.rs`; fail-first defect test on SK4 finalizer; GPU profiler verification via `scripts/gpuq try --`.

- [ ] **T7 — QKV and O-projection inner loop wave balancing.**
  - **Files:** `crates/kernels/src/linear_repacked.metal`, `crates/kernels/src/linear.rs`, `crates/engine/src/model.rs`.
  - **Intent:** In `linear_gemv_ishizuki_k3_fused3_2col` (QKV), promote 4-tile unroll integer pipeline. For `o_proj`, tune Split-K=4 threadgroup grid distribution for $K=8192$ (50 sliding layers).
  - **Target:** Save ~2.2 ms total (bring `qkv_proj` from 9.03 ms to $\le 7.6\text{ ms}$, `o_proj` from 6.63 ms to $\le 5.6\text{ ms}$).
  - **Test:** Bit-exact output check; fail-first defect test; GPU profiler timing.

- [ ] **T8 — Full Attention QK-projection tile extraction.**
  - **Files:** `crates/kernels/src/linear.rs`, `crates/engine/src/model.rs`.
  - **Intent:** Restructure QK projection dispatch for the 10 full attention layers from 192 threadgroups to 384–768 threadgroups to prevent wave starvation across the 20 M4 Pro GPU cores.
  - **Target:** Save ~0.5 ms (bring `qk_proj` from 2.03 ms to $\le 1.5\text{ ms}$).
  - **Test:** Parity against independent oracle; fail-first defect test.

- [ ] **T9 — Full End-to-End Acceptance Verification at $\ge 18.0\text{ tok/s}$.**
  - **Files:** `spec/decode-18tps-sustained/evidence/acceptance.txt`, `implementation_notes.md`, `tasks.md`.
  - **Intent:** Demonstrate sustained throughput $\ge 18.0\text{ tok/s}$ ($\le 55.55\text{ ms/tok}$) across 256 generated tokens at short, 2k, and 4k contexts with `temperature: 1.0, top_k: 64, top_p: 0.95`. Verify 100% bit-exact greedy reproducibility at `temperature: 0.0`. Verify zero swap growth.
  - **Check:** All acceptance criteria satisfied.
