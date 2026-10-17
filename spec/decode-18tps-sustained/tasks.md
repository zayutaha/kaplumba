# Tasks: Sustained 18.0+ tok/s Decode on Gemma 4 31B

- [x] **T1 — Re-profile post-T119 baseline across context depths.**
  - **Files:** `spec/decode-18tps-sustained/evidence/profile_baseline.txt`, `implementation_notes.md`.
  - **Intent:** Run per-kernel GPU profiler (`KAPLUMBA_GPU_PROFILE=1`) on the post-T119 engine across 0 ctx, 512 ctx, 2048 ctx, and 4096 ctx to record exact per-kernel timings and confirm current bottlenecks.
  - **Check/result:** Verified on real M4 Pro hardware. Total GPU own-time: 61.739 ms per token (GEMVs 58.075 ms, Non-GEMVs 3.664 ms). Gate/Up GEMV is 24.885 ms (40.3% of GPU time). Evidence saved in `spec/decode-18tps-sustained/evidence/profile_baseline.txt`.

- [ ] **T2 — Prototype and evaluate exact MCG state lookup table in Gate/Up GEMV.**
  - **Files:** `crates/kernels/src/linear_repacked.metal`, `crates/kernels/src/linear.rs`, new test `crates/engine/tests/mcg_lookup_bit_exact.rs`.
  - **Intent:** Implement a 256 KiB L1/L2 resident table mapping 16-bit code words to exact decoded MCG values, eliminating the AGX Integer+Complex multiply stall (`c0 * 0xCBAC1FEDu`).
  - **Check:** 100% bit-exact parity across all production dimensions; fail-first sabotage test; rotating-buffer GPU microbenchmark demonstrating $\ge 2.5\text{ ms}$ reduction.

- [ ] **T3 — Implement Query-Head Single-Pass Attention for sliding window up to 4,096 keys.**
  - **Files:** `crates/kernels/src/attention.metal`, `crates/kernels/src/attention.rs`, `crates/engine/src/model.rs`, new test `crates/engine/tests/query_head_attention_bit_exact.rs`.
  - **Intent:** Replace split partials and combine dispatches with a single-pass kernel launching 32 query-head threadgroups for sliding attention across keys $65 \le \text{keys} \le 4096$.
  - **Check:** Bit-exact parity against reference; fail-first sabotage test; microbenchmark showing elimination of $\approx 1.5\text{ ms}$ split-combine overhead.

- [ ] **T4 — Optimize QKV and O-projection inner loops.**
  - **Files:** `crates/kernels/src/linear_repacked.metal`, `crates/kernels/src/linear.rs`, `crates/engine/tests/`.
  - **Intent:** Address register pressure and memory tile alignment in `linear_gemv_ishizuki_k3_fused3_2col` and `linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved` to lift bandwidth towards $\ge 200\text{ GB/s}$.
  - **Check:** Bit-exact parity against reference; fail-first sabotage test; isolated A/B timing gate.

- [ ] **T5 — Full End-to-End Acceptance Verification at $\ge 18.0\text{ tok/s}$.**
  - **Files:** `spec/decode-18tps-sustained/evidence/acceptance.txt`, `implementation_notes.md`, `tasks.md`.
  - **Intent:** Demonstrate sustained throughput $\ge 18.0\text{ tok/s}$ across 256 generated tokens at short, 2k, and 4k contexts with `temperature: 1.0, top_k: 64, top_p: 0.95`.
  - **Check:** All acceptance criteria satisfied.
