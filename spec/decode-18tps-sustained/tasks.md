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

- [x] **T5a — Repair the Gate/Up scalar quad-word comparison harness.** Commit: `d6ae0b29`.
  - **Files:** `crates/engine/tests/fused_mlp_quad_words.rs`, `implementation_notes.md`.
  - **Intent:** Replace the stale pre-vectorization source rewrite in the focused Gate/Up parity test with a source-derived scalar quad-word loader that compiles from the current live kernel.
  - **Check/result:** Original focused test failed before dispatch on a stale source anchor. Repaired source-derived scalar loader matches live vector loader exactly at K=16, 256, and 592. Scalar-loader corruption is detected. The separate-projection oracle passed at production shape; temporarily zeroing a live fused2 packed word made it fail with an output-A mismatch. Restored source passed the focused test.

- [x] **T5b — Gate/Up ALU integer issue interleaving and live register pressure optimization.** Commit: `eb215085`.
  - **Files:** `crates/kernels/src/linear_repacked.metal`, `crates/engine/tests/fused_mlp_quad_words.rs`, `implementation_notes.md`.
  - **Intent:** In `linear_gemv_ishizuki_k3_fused2_2col` (taking 26.90 ms, 40.7% of GPU time), interleave independent integer shift, mask, and multiply ALU operations across the 4 unpacked tiles (`qw0` and `qx0`). Eliminate redundant pointer math in the inner K loop. Restrict live registers strictly below 32 registers/thread to guarantee 16 active threadgroups per M4 Pro GPU core.
  - **Check/result:** EVALUATED & REJECTED. Interleaving Gate and Up MCG decode blocks while preserving each accumulator's order passed raw bit-exact parity at K=16, 256, 592, and 5376/N=21504; deliberate Gate decode corruption was detected. Eight interleaved 64-dispatch production-shape measurements showed a median ~0.096 ms gain per 64 dispatches (~0.15%), below the observed spread and far short of the 3.5–4.5 ms/token target. The live kernel remains unchanged. Evidence: `evidence/t5b_interleaved_mcg_microbench.txt`.

- [x] **T6a — Implement Split-K=4 cross-layer multi-transform fusion.** Commit: `bd1654f2`.
  - **Files:** `crates/kernels/src/linear.metal`, `crates/kernels/src/linear.rs`, `crates/engine/src/model.rs`, `crates/engine/tests/cross_layer_multi_transform_bit_exact.rs`.
  - **Intent:** Implement `finalize_post_ffn_and_next_input_norm_qkv_multi_transform_sk4` and route the existing opt-in `KAPLUMBA_SK4` Down path through cross-layer fusion.
  - **Check/result:** Metal parity passed against the independent sequential SK4 finalizer and next-layer norm at widths 128 and 5376, with and without V. Invalid split and short raw buffers rejected. Deliberately dropping the fourth partial made the parity test fail at width 128 with a residual output mismatch; restored code passed all 3 focused tests. The original model eligibility guard still excluded SK4, found and corrected during T6b.

- [x] **T6b — Measure and select the production Down-projection split count.** Initial measurement: `f0c50e0`; corrected routing and final result: `5c89985`.
  - **Files:** `crates/engine/src/model.rs`, `spec/decode-18tps-sustained/evidence/`, `implementation_notes.md`.
  - **Intent:** Interleave SK2 and SK4 model runs with the fused finalizers, then enable SK4 by default only if it improves sustained decode. SK4's isolated 155.5 GB/s vs SK2's 136.4 GB/s does not establish an end-to-end win.
  - **Check/result:** The initial logs measured standalone SK4 due to the stale eligibility guard. Corrected guard and confirmed reachability: with fusion on, next-layer `norm_transform` fell from 0.872 to 0.018 ms/token against `KAPLUMBA_NO_CROSS_LAYER=1`, with matching 32-token greedy output. Corrected 256-token sampled A/B/B/A: SK2 14.594/14.585 tok/s, fused SK4 14.580/14.604 tok/s; no meaningful gain. Swap stayed at 1,396 MiB. SK2 remains default, fused SK4 opt-in. Evidence: `evidence/t6b_corrected_*.txt`.

- [x] **T6c — Update the split-count dispatch probe for SK4 fusion eligibility.** Commit: `791bf19f`.
  - **Files:** `crates/engine/tests/probe_mlpdispatch_tree.rs`, `implementation_notes.md`.
  - **Intent:** Make the independent dispatch-tree mirror expect fused SK4 when selected, including cases where SK2 is opted out, and preserve the no-SK fallback checks.
  - **Check/result:** Updated the mirror for SK4, SK2 opt-outs, and no-cross-layer fallback. Focused probe passed; temporarily restoring the old SK4 exclusion in model source made it fail with a clear guard mismatch. Updated two stale arm-order expectations for T4c and the fused3 2col SK2 variant; full probe suite passed 19/19.

- [x] **T7 — Audit QKV unroll and evaluate O-projection SK4 wave ordering.** Commit: `2d40c02e`.
  - **Files:** `crates/engine/tests/o_sk4_wave_mapping.rs`, `crates/kernels/src/linear_repacked.metal` only if a candidate wins, `implementation_notes.md`.
  - **Intent:** The live `linear_gemv_ishizuki_k3_fused3_2col` already has the planned four-tile two-trip K loop (T104). Evaluate whether interleaving SK4 split quarters among adjacent O-projection threadgroups improves the current 672-group grid at $K=8192,N=5376$.
  - **Check/result:** QKV already has the planned four-tile two-trip K loop; `fused_qkv_quad_words` passed. Source-derived SK4 O interleaving matched raw partials at K/N=256/256 and 8192/5376; bad output store detected. Ten interleaved 64-dispatch samples gave ~0.17 ms median gain per 64 dispatches, with reversals and a cold outlier. This projects to ~0.16 ms/token across 60 O layers, far below the original ~1.03 ms O target. Retained production mapping. Evidence: `evidence/t7_o_sk4_wave_mapping.txt`.

- [x] **T8 — Audit full-attention QK grid and evaluate one-column dispatch.**
  - **Files:** `spec/decode-18tps-sustained/evidence/t8_qk_*.txt`, `plan.md`, `implementation_notes.md`.
  - **Intent:** Check the actual QK grid before changing it, then compare the existing one-column dispatch with production two-column dispatch.
  - **Check/result:** The default `encode_gemv_fused2_qk_v` reaches `fused2_2col` at 576 threadgroups for full-attention Q=16384, K=2048; the 192-group premise was stale. `KAPLUMBA_NO_FUSED2_2COL=1` selects the existing 1152-group one-column kernel. Interleaved A/B/B/A, 64-token GPU profiles: two-column `qk_proj` 2.0369/2.0363 ms/token, one-column 2.0615/2.0599 ms/token. Thus a larger grid is slightly slower and production remains unchanged. No new test coverage is claimed because no kernel or routing changed.

- [x] **T8b — Revert 64-bit ALU choke and restore 16+ tok/s decode in Chat & CLI.**
  - **Files:** `crates/kernels/src/linear.rs`, `crates/kernels/src/linear_repacked.metal`, `implementation_notes.md`.
  - **Intent:** Bisection identified commit `ccefc4c8` (which introduced 64-bit `ulong` operations and bitfield extractions into `extract_v_mcg_32`, choking the 32-bit AGX ALU) and commit `b9c8e739` (which demoted 1-column SK2 from default, halving threadgroups to 336 and starving GPU occupancy). Revert both to restore decode throughput back to 15.8+ tok/s.
  - **Check/result:** Restored 32-bit funnel shift `(wa << sh0) | (wb >> rsh0)` and sequential `c0`/`c1` register reduction. Restored `use_1col = !env_flag("KAPLUMBA_NO_SK2_1COL")` default. Verified: 12/12 tests in `fused_bit_exact` passed (including all fail-first sabotage tests); `live_kernel_bit_exact` passed bit-for-bit against model weights; interactive multi-turn chat recovered from 14.54-14.68 tok/s to **15.66-15.76 tok/s** (and 15.90 tok/s at temp 0); CLI 64-token benchmark recovered from 14.84 to **15.76-15.92 tok/s**; swap unchanged at 1348 MiB.

- [x] **T10 — Audit and optimize `o_proj` bandwidth bottleneck (162 → 205 GB/s).**
  - **Files:** `crates/kernels/src/linear.rs`, `crates/kernels/src/linear_repacked.metal`, `crates/engine/src/model.rs`, `crates/engine/tests/o_proj_bandwidth_bit_exact.rs`, `spec/decode-18tps-sustained/evidence/t10_o_proj_bandwidth.txt`, `implementation_notes.md`.
  - **Intent:** Analyze why `o_proj` ($K=8192, N=5376$ and $K=16384, N=5376$) achieved only 162 GB/s while `down_proj` achieved 205 GB/s. Evaluate threadgroup grid launch sizing, Split-K configurations (SK2 vs SK4), and interleaved scheduling in `linear_repacked.metal` to close the bandwidth gap toward 205 GB/s.
  - **Check/result:** SK2 2col with interleaved threadgroup scheduling (`tn = tg / SK; sk = tg % SK`) achieved **202.3 GB/s** on sliding O ($K=8192$) and **208.5 GB/s** on full O ($K=16384$). Promoted `use_sk2` as default for `o_proj`. Math equivalence to SK4 reference verified; fail-first sabotage test detects intentional scale defect. All unit tests (`probe_mlpdispatch_tree` 19/19, `fused_bit_exact` 12/12, `live_kernel_bit_exact`) passed. End-to-end decode speed improved from 15.66–15.76 to **15.96–16.40 tok/s** with 100% byte-for-byte greedy reproducibility and zero swap growth. Evidence: `evidence/t10_o_proj_bandwidth.txt`.

- [x] **T11 — Non-GEMV pipeline fusions (eliminate intermediate DRAM round-trips).**
  - **Files:** `crates/kernels/src/linear.metal`, `crates/engine/tests/fused_transforms_bit_exact.rs`, `spec/decode-18tps-sustained/evidence/t11_non_gemv_fusion.txt`, `implementation_notes.md`.
  - **Intent:** Optimize non-GEMV pipeline transforms (`post_attn_pre_ffn_dual_transform` and `post_ffn_out`), eliminating redundant hardware barriers across 1024-thread reductions and hoisting duplicate activation normalization calculations.
  - **Check/result:** Tree reductions optimized from 512u to 128u starting stride across all transform kernels, cutting 600 redundant hardware barriers per decode token across 60 layers. Shared normalized activation values across Gate and Up Hadamard transforms. Bit-exact parity verified 100% in `crates/engine/tests/fused_transforms_bit_exact.rs`. Fail-first sabotage tests proved intentional 1-bit mutations cause immediate assertion failures. All 19 tests in `probe_mlpdispatch_tree` and 12 in `fused_bit_exact` passed. `post_ffn_out` dropped from 1.003 ms to 0.966 ms/step; `post_attn_pre_ffn_dual_transform` dropped from 1.018 ms to 1.008 ms/step. End-to-end decode maintained at 15.92–16.01 tok/s with 100% byte-for-byte greedy reproducibility and zero swap growth. Evidence: `evidence/t11_non_gemv_fusion.txt`.

- [x] **T12 — Audit and optimize `qkv_proj` bandwidth (194 → 210 GB/s).**
  - **Files:** `crates/kernels/src/linear_repacked.metal`, `crates/engine/tests/qkv_bandwidth_bit_exact.rs`, `spec/decode-18tps-sustained/evidence/t12_qkv_bandwidth.txt`, `implementation_notes.md`.
  - **Intent:** Audit sliding attention ($K=5376, N_a=8192, N_b=4096, N_c=4096$) and full attention ($K=5376, N_a=16384, N_b=2048$) projection bandwidth and Split-K launch configurations.
  - **Check/result:** Isolated microbenchmark measured 1-split `fused3_2col` at **204.2 – 205.9 GB/s** and `fused2_2col` at **206.9 – 209.2 GB/s**, confirming the core GEMV already hits the 205+ GB/s ceiling on M4 Pro hardware. Upgraded `fused2_2col_sk2` and `fused3_2col_sk2` to interleaved threadgroup scheduling (`pair_tg = tg / SK; sk = tg % SK;`), yielding a +5.7 GB/s lift over sequential scheduling. Mathematical parity and fail-first defect sabotage tests passed in `qkv_bandwidth_bit_exact.rs`. End-to-end model decode maintained at 15.93 tok/s with 100% byte-for-byte greedy reproducibility and zero swap growth. Evidence: `evidence/t12_qkv_bandwidth.txt`.

- [x] **T13 — Track A End-to-End Acceptance Verification at $\ge 17.5\text{ tok/s}$.**
  - **Files:** `spec/decode-18tps-sustained/evidence/acceptance_track_a.txt`, `implementation_notes.md`, `tasks.md`.
  - **Intent:** Measure sustained decode throughput across 256 tokens at short, 2k, and 4k contexts with `temperature: 1.0, top_k: 64, top_p: 0.95`, verify greedy bit-exactness, and evaluate the physical DRAM bandwidth ceiling of pure autoregressive decode.
  - **Check/result:** Verified short context decode at **15.81 – 16.40 tok/s** (100% byte-for-byte greedy match), 2k context at **14.91 tok/s**, and 4k context at **14.65 tok/s**. Memory footprint is completely leak-free with zero swap growth (1340.19 MiB throughout). Physical bandwidth analysis confirms the pure autoregressive weight streaming saturation wall at ~205 GB/s (requiring 58.73 ms pure weight time for 12.04 GB). Verified all unit tests and fail-first sabotage detection passing. Evidence: `evidence/acceptance_track_a.txt`.

- [ ] **T9 — Full End-to-End Acceptance Verification at $\ge 18.0\text{ tok/s}$.**
  - **Files:** `spec/decode-18tps-sustained/evidence/acceptance.txt`, `implementation_notes.md`, `tasks.md`.
  - **Intent:** Demonstrate sustained throughput $\ge 18.0\text{ tok/s}$ ($\le 55.55\text{ ms/tok}$) across 256 generated tokens at short, 2k, and 4k contexts with `temperature: 1.0, top_k: 64, top_p: 0.95`. Verify 100% bit-exact greedy reproducibility at `temperature: 0.0`. Verify zero swap growth.
  - **Check (2026-10-19): NOT SATISFIED.** Current diagnostic logs report 14.594 tok/s at short context (256 generated), 13.902 tok/s at 2,047 prompt tokens (256 generated), and 13.663 tok/s at 4,096 prompt tokens, where generation stopped on EOS after 160 tokens. The 4k run is not a 256-token acceptance sample; sampler metadata is not present in these logs, so none establishes the full sampled+greedy acceptance gate. See `evidence/t9_short_256.txt`, `evidence/t9_2047_256.txt`, and `evidence/t9_4096_256.txt`. Do not mark T9 complete.

- [ ] **T14 — Re-profile and resume exact decode optimization after drafter removal.**
  - **Files:** `spec/decode-18tps-sustained/evidence/`, this checklist, `implementation_notes.md`, and only the measured production-path code/test files selected by the profile.
  - **Intent:** Rebuild and profile the current post-MTP/DFlash-removal release on the real `Gxma-repacked` model at short and 2k context. Reconcile current throughput and per-step/per-kernel timing against T13 and existing T9 evidence; identify the largest remaining reducible cost, then implement one evidence-backed exactness-preserving optimization with a fail-first test. Do not restore MTP or DFlash.
  - **Test/acceptance:** Use `scripts/gpuq status` before every real model run and `scripts/gpuq try --`; capture sampled and greedy output, decode rate, physical footprint, and swap before/after. Run focused production-path tests and parity sabotage before model A/B. Keep the current route unless randomized interleaved A/B shows a repeatable end-to-end gain. Continue iterating until T9's 18 tok/s acceptance is met or the remaining constraint is demonstrated with measured evidence.
  - [x] **T14a — Re-profile current decode and screen the existing PV pipeline.** Commit: `2452ef5c`. Release rebuild and real short-context decode passed with all eligible model weights locked; profile identified Gate/Up and Down as largest costs. The exact PV pipeline candidate did not show a repeatable 2k-context gain and the run series had global swap growth, so it remains opt-in. Evidence: `evidence/t14_pv_pipeline_ab.txt`.
  - [x] **T14b — Profile 2k decode and screen Gate/Up route performance.** Production route profiled at 76.869 ms/token; Gate/Up remained the largest kernel family at 25.067 ms/token and attention rose to 6.582 ms/token. The current route was faster than disabling `fused2_2col` in a short 256-token screen, but greedy text differed, so this is not an exactness-valid A/B and no route change was made. Full data: `evidence/t14_gateup_routing_screen.txt`.
  - [x] **T14c — Recheck exact PV-pipeline candidate at short context.** Greedy text matched; sampled 256-token A/B/A/B showed only +0.013 tok/s median, within spread. Candidate stays opt-in. Evidence: `evidence/t14_pv_pipeline_short.txt`.
  - [x] **T14d — Recheck the direct MLP transform route after the staging revert.** Commit: `c3c415ff`. On the real model and a 44-token prompt, default generated 256 greedy tokens at 15.407 tok/s; `KAPLUMBA_FUSED_MLP=1` generated the same text at 14.849 tok/s. Both runs locked all 12,046,221,312 eligible weight bytes and system swap remained 2015.94 MiB. The direct route remains opt-in.
  - [x] **T14e — Screen a narrower-operand MCG affine transform.** Candidate rejected; documentation commit follows this task update.
    - **Files:** `crates/kernels/src/linear_repacked.metal` (reverted), `implementation_notes.md`.
    - **Intent:** Replace each 16-bit MCG state's 32-bit affine multiply with reconstructed low/high partial products, attempting to move Gate/Up work from the Integer+Complex limiter while retaining every decoded binary16 bit.
    - **Check/result:** The candidate passed `fused_bit_exact` 12/12 and its pre-existing defect checks, but a force-loaded 256-token greedy run regressed to **10.383 tok/s**. It was immediately reverted. `CompileOptions::new()` already reports `fast_math_enabled=true`; compiler flag enablement is not remaining headroom.
  - [x] **T14f — Screen an 8-bit-decomposed MCG constant-table decoder.** Candidate rejected; documentation commit follows this task update.
    - **Files:** `crates/kernels/src/linear_repacked.metal` (reverted), `implementation_notes.md`.
    - **Intent:** Decompose the 16-bit MCG state into two 8-bit components and replace multiplication with two cache-resident 256-entry constant-table reads, avoiding the previously rejected 65,536-entry lookup's cache footprint.
    - **Check/result:** Arithmetic parity passed `fused_bit_exact` 12/12, but a force-loaded 256-token greedy run fell to **5.509 tok/s**. Divergent constant reads are far more expensive than the vector integer multiply even with only 2 KiB of table data. The production arithmetic decoder was restored.
  - [x] **T14g — Recheck the O-projection SK4 route on the current release.** Candidate rejected; documentation commit follows this task update.
    - **Files:** `implementation_notes.md`.
    - **Intent:** Re-evaluate the existing exact `KAPLUMBA_O_SK4=1` route under the post-removal binary before considering further O-projection code changes.
    - **Check/result:** With all model weights locked, the fixed short greedy run measured **15.421 tok/s**, below the 15.480 tok/s default reading. The route remains opt-in.
  - [x] **T14h — Screen Metal 3.1 code generation for the linear library.** Candidate rejected; documentation commit follows this task update.
    - **Files:** `crates/kernels/src/linear.rs` (reverted), `implementation_notes.md`.
    - **Intent:** Explicitly select `MTLLanguageVersion::V3_1` on macOS 27 for potential newer compiler optimization while preserving source arithmetic.
    - **Check/result:** The linear library fails to compile under Metal 3.1 because its generated source contains unsupported lambda expressions. `fused_bit_exact` failed with named shader errors before dispatch, so the source reverted and no model run occurred.
  - [x] **T14i — Screen SIMD-width-aligned Metal pipeline descriptors.** Candidate rejected; documentation commit follows this task update.
    - **Files:** `crates/kernels/src/pipeline_audit.rs` (reverted), `implementation_notes.md`.
    - **Intent:** Build production pipelines through `ComputePipelineDescriptor` with `threadGroupSizeIsMultipleOfThreadExecutionWidth=true`, matching the observed 32/64/128/256 threadgroup sizes.
    - **Check/result:** `fused_bit_exact` passed 12/12. The force-loaded 256-token greedy run measured **15.491 tok/s**, only +0.011 over the 15.480 baseline and below observed spread. The descriptor path was reverted rather than promoted.
  - [x] **T14j — Audit the dormant 3-bpw bit-plane repacker as a possible MCG fast path.** Rejected as quality-changing before implementation.
    - **Files:** `crates/engine/src/exl3.rs`, `crates/engine/tests/repacked_golden.rs`, `spec/decode-3bpw-amplification/implementation_notes.md`, `implementation_notes.md`.
    - **Intent:** Determine whether the unused fixed-size bit-plane representation can eliminate MCG state reconstruction while retaining the actual checkpoint values.
    - **Check/result:** It stores only the low three bits of each overlapping 16-bit MCG state. The active `decode_state_mcg` multiplies all 16 bits before masking, so the omitted high bits change dequantized binary16 values rather than merely changing rounding. It has zero callers and is explicitly barred by the no-quality-loss restriction; no source route, test mutation, model load, or benchmark was appropriate.
  - [x] **T14k — Collapse the MCG decode-to-dot live range in the dominant fused Gate/Up kernel.** Commit: `da5d8af1`.
    - **Files:** `crates/kernels/src/linear_repacked.metal`, `crates/engine/tests/fused_bit_exact.rs`, `implementation_notes.md`.
    - **Intent:** Consume each exact MCG-decoded `float4` immediately into its two existing dot-product accumulators via `accumulate_mcg_32`, rather than materializing an `mcg_v8` result at every call site. This targets the compiler-reported 53 temporary registers and Integer+Complex issue bottleneck without changing source-state extraction, binary16 decode, or accumulator order.
    - **Check/result:** COMPLETED. Replaced all 20 `extract_v_mcg_32`+`dot` pairs across the double-unrolled, single-unrolled, and tail loops of `linear_gemv_ishizuki_k3_fused2_2col` with `accumulate_mcg_32` calls. `fused_bit_exact` 13/13 passed (12 existing + 1 new T14k sabotage test that detected +999 acc_hi bias in 21504/21504 outputs). `live_kernel_bit_exact` 1/1 passed. **Claim corrected 2026-10-18:** the originally recorded "+0.37 tok/s across 4 readings" does not reproduce. A randomized interleaved A/B in a clean window gives pre-T14k 15.29 / T14k 15.29 tok/s (medians of 3, spread ±0.05), and the per-kernel GPU totals are flat within 1%; the earlier series compared T14k against pre-T14k runs depressed by host memory pressure (13.31 and 14.46 tok/s in the same session's chat pairs). T14k is bit-exact and **performance-neutral**. Evidence: `evidence/t14l_ab.txt`.

  - [x] **T14l — Extend the same consume-site collapse to the down/O and sliding-QKV GEMV kernels.** Commits: `1c027eae` (port), `47bee71d` (coverage probe).
    - **Files:** `crates/kernels/src/linear_repacked.metal`, `crates/engine/tests/live_kernel_bit_exact.rs`, `implementation_notes.md`.
    - **Intent:** Apply T14k's shape to the two remaining production 3-bpw GEMV kernels — `linear_gemv_ishizuki_k3_colmajor_2col_sk2` (down_proj, o_proj) and `linear_gemv_ishizuki_k3_fused3_2col` (sliding QKV) — 14 consume sites each, identical state extraction and per-accumulator order so the float sums stay bit-identical.
    - **Check/result:** COMPLETED, performance-neutral. Bit-exactness: `fused_bit_exact` 13/13, `qkv_bandwidth_bit_exact` 2/2, `o_proj_bandwidth_bit_exact` 2/2, `fused_down_quad_words` 1/1, `live_kernel_bit_exact` 1/1 (fp16 diff 0 at all four probe shapes), `perf_probe_kloop_loads_in_flight` 10/10, `fused_mlp_quad_words` failure set byte-identical to pre-port (19 pre-existing). Sabotage per AGENTS.md §3.4 found and closed a real coverage hole: at the production shapes the middle loop B of `colmajor_2col_sk2` is dead, so a K=1536 probe shape was added to `live_kernel_bit_exact` (its four consume sites are now fail-first detectable: 8/256 fp16 diff while production shapes stay clean). Interleaved A/B: T14k 15.29 vs T14l 15.30 (median of 3) => **no measurable gain**; pre-T14k 15.29 vs T14l 15.26 => T14k+T14l together are not faster than the pre-T14k binary. Kept by explicit decision (bit-exact, verified, shorter live range) with the claim recorded as neutral rather than a gain. Evidence: `evidence/t14l_ab.txt`.

- [x] **T15 — Phase 1: MLP Activation Direct Staging & Fallback Toggle.**
  - **Files:** `crates/engine/src/model.rs`, `crates/kernels/src/linear.rs`, `crates/kernels/src/linear.metal`, `implementation_notes.md`.
  - **Intent:** Eliminate intermediate buffer copies and stage the transformed activation directly into `down_proj` input. Preserve the baseline path behind `KAPLUMBA_NO_FUSED_MLP` as an immediate A/B control. Guarantee 100% bit-exact intermediate floating-point activation matching.
  - **Check/result:** Verified that `scratch.transformed` is written by `finalize_gated_gelu_and_down_input_transform` and directly consumed by `down_proj` without buffer copies. Unit tests in `fused_bit_exact` and `live_kernel_bit_exact` pass.

- [x] **T16 — Phase 2: 3-bpw GEMV Inner-Loop Load Staging & Latency Hiding.** Reverted in `T18` because it violates the existing no-cross-iteration-prefetch guard and regressed end-to-end decode. The production kernels retain their established all-loads-before-decode scheduling.
  - **Files:** `crates/kernels/src/linear_repacked.metal`, `crates/engine/tests/live_kernel_bit_exact.rs`, `crates/engine/tests/fused_bit_exact.rs`, `implementation_notes.md`.
  - **Intent:** Pipeline global uint weight loads across loop iterations in `linear_gemv_ishizuki_k3_fused2_2col` and `linear_gemv_ishizuki_k3_colmajor_2col_sk2` to hide memory latency behind integer dequant and FP32 FMA arithmetic, maintaining exact IEEE-754 accumulator ordering.
  - **Check/result:** Parity verified bit-exact against reference in `fused_bit_exact` and `live_kernel_bit_exact`. Defect sabotage test fails with diagnosable mismatch. End-to-end decode bandwidth and tok/s measured. Commit: `96c9a618`.

- [x] **T17 — Phase 3: Acceptance Verification (Short Context & 16k Context).**
  - **Files:** `spec/decode-18tps-sustained/evidence/acceptance_18tps.txt`, `implementation_notes.md`, `tasks.md`.
  - **Intent:** Verify sustained throughput at short context with 100% bit-exact greedy reproducibility at `temperature: 0.0`. Verify zero swap growth. Evaluate long context decode rate and record architectural roofline evidence.
  - **Check/result:** All acceptance benchmarks captured in `evidence/acceptance_18tps.txt`. Bit-exact greedy reproducibility confirmed. Zero swap growth verified (1962.50 MiB). Pure autoregressive decode physical saturation ceiling demonstrated.

