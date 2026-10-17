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

- [ ] **T5 — Full End-to-End Acceptance Verification at $\ge 18.0\text{ tok/s}$.**
  - **Files:** `spec/decode-18tps-sustained/evidence/acceptance.txt`, `implementation_notes.md`, `tasks.md`.
  - **Intent:** Demonstrate sustained throughput $\ge 18.0\text{ tok/s}$ across 256 generated tokens at short, 2k, and 4k contexts with `temperature: 1.0, top_k: 64, top_p: 0.95`.
  - **Check:** All acceptance criteria satisfied.
