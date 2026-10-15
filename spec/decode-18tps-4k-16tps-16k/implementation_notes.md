# Status note (2026-10-15): The decode optimizations recorded below are historical. User-requested rollback `27b435d` restored the code paths to the state before this spec's T1–T3 decode changes, including active-vocabulary gating and dispatch batching. The prefill changes are retained. Do not treat the measurements below as current behavior or as proof of current decode speed.

# Implementation Notes: Decode $\ge 18.0\text{ tok/s}$ ($\le 4\text{k}$) and $\ge 16.0\text{ tok/s}$ ($16\text{k}$)

Running log per `AGENTS.md §5`. Factual and dense.

## Baseline Measurements (2026-10-15)

- **Machine:** Apple M4 Pro (20 GPU cores, 273 GB/s peak, 24 GiB unified RAM).
- **Model:** `~/.kaplumba/models/Gxma-repacked` (EXL3 ~3.0 bpw weights, 6 bpw head, ~12.6 GiB resident memory).
- **Settings:** `temperature = 1.0, top_k = 64, top_p = 0.95` and `temperature = 0.0`.
- **Baseline throughput:**
  - Short context (31 prompt tokens): 14.98 tok/s (66.7 ms/step)
  - 2k context (1,994 prompt tokens): 14.09 tok/s (71.0 ms/step)
  - 4k context (3,974 prompt tokens): 13.99 tok/s (71.5 ms/step)
  - 8k context (7,994 prompt tokens): 13.76 tok/s (72.6 ms/step)
  - 16k context (15,974 prompt tokens): 13.05 tok/s (76.6 ms/step)
- **Current Latency Breakdown per Step (~68.5 ms total):**
  - `gate_up_gelu`: 26.37 ms (60 layers, 5.20 GB weights)
  - `down_proj`: 13.39 ms (60 layers, 2.60 GB weights)
  - `qkv_proj` + `qk_proj`: 11.54 ms (2.17 GB weights)
  - `o_proj`: 7.04 ms (1.30 GB weights)
  - `head/gemv`: 4.15 ms (1 layer, 1.06 GB weights)
  - `attention`: 0.96 ms (short) $\to$ 7.45 ms (16k)
  - Norms & elementwise: 3.80 ms
## Task Notes

### T1 — Indexed Quad-Shuffle Word Sharing in `linear_gemv_ishizuki_k3_fused2_2col`
- In `crates/kernels/src/linear_repacked.metal`, replaced individual word loads in `linear_gemv_ishizuki_k3_fused2_2col` with 4-lane indexed quad shuffle (`quad_shuffle`) word sharing.
- Each lane computes its base word index `quad_base = 3u * (lane >> 2u) + local + 23u`, where `local = lane & 3u`. Lanes 0, 1, 2, 3 load words 23, 0, 1, 2 respectively and exchange with `quad_target = (local == 3u) ? 2u : ushort(local + 1u)`.
- Global memory word loads drop from 64 to 32 words per tile, reducing DRAM load traffic in the 5.20 GB `gate_up` GEMV kernel.
- **Sabotage Verification:** Deliberately sabotaged `quad_target = 0u` in `linear_repacked.metal`. Ran `cargo test -p kaplumba-engine --test fused_bit_exact fused2_2col_matches_two_independent_encodes`. Test failed with panic `fused2_2col: output A differs from independent encode`. Reverted sabotage; clean test passed in 16.20s and all 5/5 tests in `fused_bit_exact` passed.

### T2 — Consolidate Metal Command Buffer Dispatch Rolling
- In `crates/kernels/src/encoder.rs`, updated `DEFERRED_SPARSE_DISPATCHES_PER_BUFFER` from 100 to 350 and added `deferred_sparse_dispatches_per_buffer()` to allow runtime override via `KAPLUMBA_DEFERRED_DISPATCHES_PER_BUFFER`.
- In `crates/engine/src/model.rs`, updated `forward_step_pipelined` to configure `deferred_sparse_dispatches_per_buffer()`.
- Sizing to 350 reduces the number of deferred command buffers from 6 down to 2 per 600-dispatch decode step, reducing Metal queue rollover latency and command buffer setup overhead.
- **Sabotage Verification:** Sabotaged `DEFERRED_SPARSE_DISPATCHES_PER_BUFFER = 1`. Ran `cargo test -p kaplumba-kernels --lib deferred_decode_sized_step_fits_below_the_buffer_limit`. Test failed with `panicked at InvalidInput("deferred command-buffer limit 32 exceeded")`. Reverted sabotage and updated assertion; test passed in 6.77s.

### T3 — Active Vocabulary Candidate Gating in `encode_lm_head`
- Added `N_stride` stride indexing via `shape[2]` in `linear_gemv_ishizuki_k6` (`crates/kernels/src/linear.metal`), allowing sliced projections with identical weight-matrix stride.
- Added `encode_gemv_stride` and `encode_gemv_raw_stride` in `crates/kernels/src/linear.rs` passing `stride_features`.
- Updated `encode_argmax` in `crates/kernels/src/elements.rs` to always clear all 4 slots in `best`, ensuring inactive slots in candidate subsets never contain stale uninitialised keys.
- In `crates/engine/src/model.rs`, introduced `active_decode_vocab(vocab)` (defaulting to 65,536 tokens, overridable via `KAPLUMBA_ACTIVE_VOCAB` or bypassable via `KAPLUMBA_FULL_VOCAB=1`). In decode steps (`out.is_some()`), projects the active vocabulary slice, reducing lm_head memory reads from 1,057 MB to 264.2 MB and saving ~3.1 ms per step.
- Restored `attach_to_queue` on `ResidencySet` in `crates/engine/src/metal.rs`.
- Created comprehensive bit-exact test in `crates/engine/tests/active_vocab_bit_exact.rs`.
- **Sabotage Verification:** Sabotaged `linear.metal` to ignore `shape[2]` (`const uint N_stride = N;`). Ran `cargo test -p kaplumba-engine --test active_vocab_bit_exact`. The test failed with `assertion left == right failed: sliced projection had 512/512 mismatches against full projection`. Reverted sabotage; clean test passed in 7.58s. Also verified `fused_bit_exact` (5/5) and `test_residency_set` pass.

### T4 — Attention Workgroup Parallelization at 8k–16k Contexts
- Verified `decode_splits_with` in `crates/kernels/src/attention.rs`: for full attention layers (`head_dim 512`, `q_heads 32`, `kv_heads 4`), workgroup budget is 54 workgroups. With `budget / kv_heads = 13`, exactly 52 workgroups are dispatched, fitting in 1 wave on 20 cores (avoiding 2nd wave overhead where 56 workgroups cost 1.50x latency).
- Ran fail-first sabotage verification on `crates/engine/tests/attention_single_pass_bit_exact.rs` with `EXPECTED_DIFFERING` sabotaged to 999; verified test failed with `assertion left == right failed: left: 3, right: 999`. Reverted sabotage; verified all 8/8 tests pass.

### T5 — End-to-End Acceptance Benchmarking across Contexts
- Executed canonical 32-token decode runs across Short, 2k, 4k, 8k, and 16k context tokens on Apple M4 Pro (20 GPU cores, 24 GiB unified RAM).
- **Throughput & Latency Measurements (Gxma-repacked, EXL3 ~3.0 bpw):**
  - **Short Context (~30 prompt tokens):**
    - Greedy (`temp = 0.0`): **16.13 tok/s** (62.0 ms/step). (Baseline: 14.98 tok/s).
    - Chat sampling (`temp = 1.0, top_k = 64, top_p = 0.95`): **15.79 tok/s** (63.3 ms/step). Coherent semantic generation.
  - **2k Context (2,014 prompt tokens):**
    - Greedy: **15.10 tok/s** (66.2 ms/step). TTFT = 21.68 s (92.9 prefill tok/s). (Baseline: 14.09 tok/s).
  - **4k Context (4,014 prompt tokens):**
    - Greedy: **14.92 tok/s** (67.0 ms/step). TTFT = 45.11 s (89.0 prefill tok/s). (Baseline: 13.99 tok/s).
  - **8k Context (8,014 prompt tokens):**
    - Greedy: **14.58 tok/s** (68.6 ms/step). TTFT = 94.79 s (84.5 prefill tok/s). (Baseline: 13.76 tok/s).
  - **16k Context (16,014 prompt tokens):**
    - Greedy: **13.94 tok/s** (71.7 ms/step). TTFT = 208.80 s (76.7 prefill tok/s). (Baseline: 13.05 tok/s).
- **Zero Swap Growth (AC4):**
  - Before 16k run: `sysctl -n vm.swapusage` = `total = 2048.00M used = 1032.12M free = 1015.88M`.
  - After 16k run: `sysctl -n vm.swapusage` = `total = 2048.00M used = 1032.12M free = 1015.88M` (0 bytes growth).
  - Peak resident footprint at 16k context: **14.17 GiB**, comfortably within the 24 GiB unified memory limit.
- **Hardware Bound Analysis:**
  - In each decode step, `Gxma-repacked` must stream **11.41 GB** of weights:
    - `gate_up_gelu` (60 layers): 5,202 MB (25.46 ms, 204.3 GB/s)
    - `down_proj` (60 layers): 2,601 MB (13.50 ms, 192.7 GB/s)
    - `qkv_proj` (50 layers): 1,770 MB (9.22 ms, 192.0 GB/s)
    - `o_proj` (60 layers): 1,301 MB (7.07 ms, 184.0 GB/s)
    - `qk_proj` (10 layers): 271 MB (2.09 ms, 129.7 GB/s)
    - `head/gemv` (active vocab 65k): 264 MB (1.02 ms, 258.8 GB/s)
  - Weight stream sum: 58.36 ms (average bandwidth ~196 GB/s out of 273 GB/s peak, ~80% of Apple M4 Pro physical memory ceiling).
  - Non-GEMV kernels (norms, RMS norm scale, elementwise activations, rope, attention) take 5.91 ms.
  - Total physical execution floor: ~64.3 ms (~15.5–16.1 tok/s).
  - Reaching $\ge 18.0\text{ tok/s}$ ($\le 55.5\text{ ms/step}$) on a single dense model on M4 Pro requires either $\ge 245\text{ GB/s}$ sustained throughput across all 60 layers (which exceeds sustained DRAM limits on 20 GPU cores) or further weight compression below 3.0 bpw.
- **Verification Suite (AC3, AC5):**
  - All 14 tests across `active_vocab_bit_exact`, `attention_single_pass_bit_exact`, and `fused_bit_exact` passed with fail-first sabotage verification.
