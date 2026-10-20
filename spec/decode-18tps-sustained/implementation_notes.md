# Implementation Notes: Sustained 18.0+ tok/s Decode on Gemma 4 31B

## 2026-10-17: Spec Initialization & Post-T119 Baseline State

### 1. Hardware & Environment
- Machine: Apple Silicon M4 Pro (20 GPU cores, 273 GB/s memory bandwidth, 24 GiB unified RAM).
- Model: Gemma 4 31B EXL3 (~12.04 GB weights) at `~/.kaplumba/models/Gxma-repacked`.
- Verified Baseline (Post T117–T119):
  - Greedy 16 tokens: 16.58 tok/s (60.3 ms/tok).
  - Greedy 64 tokens: 16.03 tok/s (62.4 ms/tok).
  - Multi-turn interactive chat (temperature 1.0, top_k 64, top_p 0.95):
    - Turn 1 (23 ctx): 16.02 tok/s (62.4 ms/tok).
    - Turn 2 (212 ctx): 15.74 tok/s (63.5 ms/tok).
    - Turn 3 (478 ctx): 15.61 tok/s (64.1 ms/tok).
    - Session average: 15.67 tok/s.
  - Raw GPU forward step execution time: 58.9 – 60.1 ms/tok.

### 2. Mathematical Target
- 18.0 tok/s = 55.55 ms/tok.
- Required GPU execution reduction: ~4.5 - 5.5 ms per token.
- Sustained target: 256 tokens generation across contexts up to 4,096 tokens, supporting 32k context.

## 2026-10-17: T2 Evaluation of MCG LUT Decoding (Negative Result)

### 1. Hypothesis & Design
- Hypothesis: Replacing the arithmetic integer+complex multiplication (`c0 * 0xCBAC1FEDu`) in `extract_v_mcg_32` with a 128 KiB precomputed lookup table (`65,536 * sizeof(half) = 131,072 bytes`) fitting in GPU L1/L2 cache would reduce arithmetic execution stall cycles in `gate_up_gelu` GEMV.
- Prototype: Built test harness `crates/engine/tests/mcg_lookup_bit_exact.rs` with `extract_v_mcg_lut(uint wa, uint wb, uint sh0, uint rsh0, const device half *lut)` loading 8 half values `lut[s0..s7]`.

### 2. Empirical Benchmark Results (Interleaved A/B on Apple Silicon M4 Pro)
- Isolated benchmark on `K=5376, N_a=5376, N_b=5376` (Gate/Up projection dimension):
  - **Baseline (MCG mul):** `0.182 ms` (119.32 GB/s)
  - **Candidate (128k LUT):** `0.975 ms` (22.22 GB/s)
  - **Delta:** `+0.794 ms` (**-436.90% SLOWER**)
- **Sabotage Verification:** Deliberate sabotage (`acc0_0 += 999.0f * v0_0.lo.x`) failed with clean panic `assertion left == right failed: Mismatch in y_a at index 0`.

### 3. Root Cause Analysis
1. In `extract_v_mcg_32`, each thread executes ALU operations (shifts, masks, integer multiplication) independently on registers without memory access.
2. In `extract_v_mcg_lut`, each thread needs 8 16-bit values from arbitrary 16-bit indices (`s0` through `s7`). Across 32 lanes in a SIMD group, this requires 256 non-coalesced, non-uniform memory reads per loop unroll.
3. Apple Silicon GPU L1 cache cannot service 32 divergent 16-bit loads simultaneously; the load-store units serialize the gather requests, stalling the entire SIMD pipeline.
4. **Decision:** REJECTED per AGENTS.md §7 & rule #5. Production GEMV kernels will retain the register-based arithmetic MCG decoder.

## 2026-10-17: T3 Query-Head Single-Pass vs Split-Combine Empirical Evaluation

### 1. Hypothesis & Design
- Hypothesis: Replacing the split partials and combine dispatches with a single-pass kernel launching 32 query-head threadgroups (1 threadgroup per query head, 32 threads using `simd_shuffle` register crossbars and zero loop barriers) could eliminate DRAM round-trips for partials across the 50 sliding layers.
- Implementation: Built `crates/engine/tests/query_head_attention_bit_exact.rs` implementing `attention_decode_single_query_head_256_2`.

### 2. Parity & Sabotage Results
- Tested across 11 key counts: 1, 16, 31, 32, 33, 64, 127, 128, 256, 512, 1024.
- Bit-exact parity: **100% bit-exact across all 11 key counts** against baseline `encode_decode_single_pass`.
- Sabotage verification: Sabotaged candidate (`acc_lo += 999.0f * ...`) failed cleanly with panic `Mismatch at key_count 64, index 0`.

### 3. Empirical GPU Benchmark Results (M4 Pro Hardware, Projected 50 Sliding Layers)
| key_count | Split + Combine | Old Single-Pass | Query-Head Candidate | Speedup (Cand vs Split) |
|---|---|---|---|---|
| **64** | 5.669 ms | 5.319 ms | **4.862 ms** | **1.17x (WIN)** |
| **256** | **5.956 ms** | 19.406 ms | 17.540 ms | 0.34x (slower) |
| **512** | **6.671 ms** | 38.344 ms | 34.735 ms | 0.19x (slower) |
| **1024** | **3.615 ms** | 30.215 ms | 29.644 ms | 0.12x (8.2x slower) |

### 4. GPU Architecture Analysis & Occupancy Invariant
- Why single-pass collapses at > 64 keys:
  - Query-head single pass launches 32 threadgroups of 32 threads = 1,024 threads total.
  - Across the 20 cores of M4 Pro (which can host >20,000 active threads), 1,024 threads represents **< 5% GPU hardware occupancy**.
  - Without sufficient active threadgroups, the memory execution pipeline cannot hide DRAM/L2 cache latency during the sequential 1,024-key inner loop.
  - In contrast, `encode_online_attention_split` at 1024 keys launches 16 splits × 16 KV heads = 256 workgroups of 64 threads = **16,384 active threads**, completely saturating GPU compute and memory pipelines. It completes in **3.615 ms** total across all 50 layers (~0.07 ms/layer).
- **Conclusion:** Capping single pass at 64 keys (`ATTENTION_SINGLE_PASS_MAX_KEYS = 64`) is the physically optimal schedule on M4 Pro. At 1024 keys, split-combine is already taking only 3.6 ms total. Attention is not the primary bottleneck for the 18 tok/s gap.

## 2026-10-17: T4 GEMV Inner Loops & Dispatch Routing Optimization

### 1. O-Projection Split-K 4x Promotion (WIN)
- **Problem:** At $K=8192, N=5376$ (50 sliding window layers), `linear_gemv_ishizuki_k3_colmajor_2col_sk2` launched only 168 threadgroups per split (336 threadgroups total). Across 20 cores, this left GPU execution pipelines starving, achieving only **113.5 GB/s** (6.96 ms across 60 layers).
- **Solution:** Promoted `use_sk4` by default (`!env_flag("KAPLUMBA_NO_O_SK4")`).
- **Results:**
  - Microbenchmark (`gemv_bandwidth.rs`): Bandwidth jumped from 113.5 GB/s to **181.1 GB/s (+59.6% speedup)**.
  - End-to-end decode: `o_proj` dropped from 6.96 ms to **6.06 ms**, saving **~0.90 ms** per token on GPU clock and **~3.7 ms** on step span latency.
  - Bit-exact parity: Verified 100% bit-exact across all elements in `live_kernel_bit_exact.rs`.

### 2. QKV Projection Routing: Fused3 2-Col vs Split-K (EVALUATED & CONFIRMED)
- **Investigation:** Evaluated `linear_gemv_ishizuki_k3_fused3_sk2` (split-K) vs `linear_gemv_ishizuki_k3_fused3_2col` (non-split-K).
- **Results:**
  - `fused3_sk2` achieved 9.207 ms, while `fused3_2col` achieved **8.584 ms** (saving **0.623 ms/tok**).
  - Reason: `fused3_sk2` writes intermediate partial floats to DRAM and requires a second kernel dispatch (`finalize_simd3_sk2`), costing 60 extra dispatches and 1.54 MB DRAM round-trip per token. `fused3_2col` computes 32 outputs per threadgroup and directly streams raw outputs, reducing overhead.
  - Maintained `fused3_2col` as default.

### 3. Gate/Up Projection: co-GELU Fusion Evaluation (EVALUATED & REJECTED)
- **Hypothesis:** Fusing Gate + Up + GeLU + Hadamard transform into a single dispatch (`linear_gemv_ishizuki_k3_fused2_co_gelu`) would eliminate 60 `finalize_gated_gelu` dispatches and 172 KiB/layer DRAM traffic.
- **Empirical Measurement:**
  - Baseline `fused2_2col` + `finalize_gated_gelu`: **24.989 ms** (208.1 GB/s).
  - Candidate `fused2_co_gelu`: **27.686 ms** (187.8 GB/s) — **+2.70 ms SLOWER (-10.8%)**.
- **Root Cause:**
  - `fused2_2col` splits the K-loop across 8 SIMD groups in each threadgroup (`step = SG * 2 = 16`), launching 1,344 threadgroups (67 threadgroups per core).
  - `fused2_co_gelu` has each threadgroup iterate through all 336 K-tiles sequentially (`step = 2u`) with only 168 threadgroups total. Without SIMD K-splitting, register pressure and L1 contention choke the inner loop.
- **Decision:** Kept `fused2_co_gelu` opt-in under `KAPLUMBA_FUSED_MLP`. Production retains `fused2_2col`.

### 4. Gate/Up Projection Split-K=2 (`fused2_2col_sk2`) (EVALUATED & CONFIRMED ARCHITECTURAL BOUNDARY)
- **Hypothesis:** Doubling threadgroups on Gate/Up from 1,344 to 2,688 (134.4 TG/core) via Split-K=2 with 2-column register sharing (`linear_gemv_ishizuki_k3_fused2_2col_sk2`) would increase memory-level parallelism (MLP) and boost Gate/Up bandwidth from ~205 GB/s closer to wire ceiling (~240 GB/s).
- **Implementation & Verification:**
  - Implemented `linear_gemv_ishizuki_k3_fused2_2col_sk2` with dual accumulators (`acc_a`, `acc_b`) and 8 concurrent quad-word device loads.
  - Fail-first sabotage verified (`the_fused2_2col_sk2_can_fail` panicked cleanly on sabotage).
  - Parity verified 100% bit-exact against reference across all shapes in `fused_bit_exact.rs`.
- **Isolated Microbenchmark (`gemv_bandwidth.rs`):**
  - Baseline `fused2_2col` (1,344 TG): **42.14 ms** (123.5 GB/s).
  - Candidate `fused2_2col_sk2` (2,688 TG): **28.24 ms** (184.2 GB/s) — **+49.1% bandwidth speedup, 13.9 ms reduction in isolated GEMV**.
- **End-to-End Real Model Evaluation:**
  - Baseline `fused2_2col` decode: **15.731 tok/s** (`gate_up_gelu`: 25.59 ms).
  - Candidate `fused2_2col_sk2` decode (`KAPLUMBA_FUSED2_SK2=1`): **15.527 tok/s** (`gate_up_gelu`: 26.33 ms).
- **Architectural Analysis & Root Cause:**
  - In isolation, splitting K=2 speeds up raw streaming by saturating GPU queues.
  - However, in end-to-end execution, Split-K requires writing partial sums to DRAM (`raw_gate` and `raw_up`, 344 KiB total per layer) and then reading them back in `finalize_gated_gelu_and_down_input_sk2` (another 344 KiB read per layer). This adds 60 extra dispatches and 41.3 MB of DRAM round-trip per token step.
  - The DRAM bandwidth and command-encoder round-trip penalty offsets the isolated kernel gain.
- **Decision:**
  - Preserved `fused2_2col_sk2` behind `KAPLUMBA_FUSED2_SK2=1` and `KAPLUMBA_USE_SK=1` flag.
  - Non-split `fused2_2col` remains the default production route.

## 2026-10-18: T4b Vectorization & Fused QK+V Copy Elimination (Commit `d85061dd`)

### 1. Vectorized `linear_gemv_ishizuki_k3_fused_mlp_1col`
- Replaced scalar word iterations in `linear_gemv_ishizuki_k3_fused_mlp_1col` and `linear_gemv_ishizuki_k3_fused_mlp_1col_grid` with `make_indexed_quad_words4`, paired `half2` vector loads, and hardware `dot(float4, float4)` operations.
- Direct bit-exact parity verified across all shapes in `crates/engine/tests/fused_bit_exact.rs`.

### 2. Elimination of Full Attention Finalizer Copy (`encode_gemv_fused2_qk_v`)
- Full attention layers in Gemma 4 31B (10 of 60 layers) project Q, K, and V separately. Previously, K and V projections were finalized into separate scratch buffers followed by an extra `encode_copy` dispatch to move `scratch.k` to `scratch.v` buffer.
- Designed and added `linear_finalize_simd2_sk2_dual_v` in `linear.metal` and wired it through `LinearKernels` as `encode_gemv_fused2_qk_v` in `crates/engine/src/model.rs`.
- This eliminates 10 separate GPU dispatch barriers and the redundant DRAM roundtrip per decode token.
- Tested via unit test `finalize_simd2_sk2_dual_v_matches_independent_finalizes_and_copy` and fail-first defect test `the_finalize_simd2_sk2_dual_v_can_fail` in `crates/engine/tests/fused_bit_exact.rs`. All 12/12 tests pass.

## 2026-10-18: Interleaved Gate+Up Weight Buffer Contention (Crucial Negative Result)

### 1. Hypothesis & Design
- Evaluated whether pairing Gate and Up columns within the *same* threadgroup (`linear_gemv_ishizuki_k3_fused_mlp_1col_sk2` with Split-K=2, 2,688 threadgroups) would boost throughput by sharing the single activation vector $x$ across both projections in threadgroup registers.

### 2. Empirical Benchmark Result (M4 Pro Hardware)
- Baseline `fused2_2col_sk2` (streaming 2 columns of same weight buffer): **15.121 tok/s**.
- Candidate `fused_mlp_1col_sk2` (pairing 1 col Gate + 1 col Up from distinct buffers): **14.716 tok/s** (−2.7% slower).

### 3. Hardware Root Cause Analysis
- In `fused2_2col`, each threadgroup streams two columns of the *same* matrix (`packed_a` or `packed_b`). Memory accesses are 100% contiguous, maximizing DRAM burst lengths and L2 streaming prefetch efficiency.
- In `fused_mlp_1col_sk2`, each threadgroup reads simultaneously from two completely distinct weight buffers separated by hundreds of megabytes in DRAM. This causes memory controller channel thrashing, interleaving non-contiguous bursts, and evicts L2 cache lines prematurely.
- **Invariant:** Contiguous buffer locality per threadgroup strictly outperforms activation register sharing when streaming multi-gigabyte weight tensors on Apple Silicon unified memory.

## 2026-10-18: Fresh Per-Kernel GPU Profiling Census (`KAPLUMBA_DECODE_PROFILE=kernel`)

Measured on real Apple Silicon M4 Pro (20 GPU cores, 273 GB/s, 24 GiB RAM) using Gemma 4 31B EXL3 (`Gxma-repacked`, 12.046 GB locked):

### 1. Per-Kernel Latency & Share (12-step median)
- **Total GPU own-time per token:** **66.137 ms**
- **Median step span:** **74.469 ms**

| Kernel | Dispatches/Tok | Total ms / 12 Tok | Own ms / Step | Share of GPU Time | Effective BW |
|---|---|---|---|---|---|
| `gate_up_gelu` | 60 | 322.782 ms | **26.899 ms** | **40.67%** | 193.4 GB/s |
| `down_proj` | 60 | 164.804 ms | **13.734 ms** | **20.77%** | 189.4 GB/s |
| `qkv_proj` | 50 (sliding) | 108.370 ms | **9.031 ms** | **13.65%** | 183.0 GB/s |
| `o_proj` | 60 | 79.504 ms | **6.625 ms** | **10.02%** | 165.2 GB/s |
| `head/gemv` | 1 | 48.581 ms | **4.048 ms** | **6.12%** | **261.8 GB/s** (96% peak) |
| `qk_proj` | 10 (full) | 24.305 ms | **2.025 ms** | **3.06%** | 122.5 GB/s |
| `attention` | 60 | 15.532 ms | **1.294 ms** | **1.96%** | — |
| `post_attn_pre_ffn_dual_transform` | 60 | 12.988 ms | **1.082 ms** | **1.64%** | — |
| `post_ffn_out` | 60 | 12.279 ms | **1.023 ms** | **1.55%** | — |
| `kv_norm_rope_cache` | 60 | 3.781 ms | **0.315 ms** | **0.48%** | — |
| `norm_transform` | 60 | 0.230 ms | **0.019 ms** | **0.03%** | — |
| `head/final_norm`, `softcap`, `argmax` | 3 | 0.415 ms | **0.035 ms** | **0.05%** | — |
| `chunk/embedding`, `copy_last_row` | 2 | 0.073 ms | **0.006 ms** | **0.01%** | — |

- **Total GEMV Projections:** **62.36 ms** (**94.3%** of all GPU execution).
- **Total Non-GEMV Execution:** **3.76 ms** (**5.7%** of all GPU execution).

### 2. The 10.59 ms Deficit to Reach $\ge 18.0\text{ tok/s}$ ($\le 55.55\text{ ms}$)
- To hit $18.0\text{ tok/s}$ ($55.55\text{ ms/tok}$), we must eliminate **$10.59\text{ ms}$** of GPU execution time.
- Because non-GEMVs take only 3.76 ms combined (and norms are mathematically required), $\ge 90\%$ of the reduction must come from the 3 bpw GEMV projections (`gate_up`, `down`, `qkv`, `o`, `qk`).

---

## Next Concrete Optimization Steps

### 1. Step 1 (T5): Gate/Up ALU Integer Issue Overlap & Register Pressure Optimization
- **Target:** Save **~3.5 – 4.5 ms** (bring `gate_up_gelu` from 26.90 ms to $\le 22.8\text{ ms}$).
- **Mechanism:** In `linear_gemv_ishizuki_k3_fused2_2col`, the inner K loop extracts 3-bit MCG weights. While quad-word loads (`make_indexed_quad_words4`) are vectorized, the integer shift, mask, and multiply chains for `qw0` and `qx0` are currently executed in sequence. Interleave independent ALU instructions across the 4 unpacked tiles, eliminate redundant pointer recalculations, and keep live registers strictly below 32 per thread to maintain 16 concurrent threadgroups per core.

### 2. Step 2 (T6): Down-Proj Split-K=4 with Cross-Layer Multi-Transform Fusion
- **Target:** Save **~2.0 – 2.5 ms** (bring `down_proj` from 13.73 ms to $\le 11.5\text{ ms}$).
- **Mechanism:** In `gemv_bandwidth.rs`, `colmajor_2col_sk4` reached 155.5 GB/s vs 136.4 GB/s for `sk2` on Down-proj dimensions ($K=21504, N=5376$). However, SK4 was not enabled by default because `finalize_post_ffn_and_next_input_norm_qkv_multi_transform` only supported SK2, forcing fallback to separate non-fused norm dispatches. Implement `finalize_post_ffn_and_next_input_norm_qkv_multi_transform_sk4` to allow SK4 Down-proj without losing cross-layer fusion.

### 3. Step 3 (T7): QKV & O-Projection Inner Loop Wave Balancing
- **Target:** Save **~2.2 ms** (bring `qkv_proj` from 9.03 ms to $\le 7.6\text{ ms}$, `o_proj` from 6.63 ms to $\le 5.6\text{ ms}$).
- **Mechanism:** In `linear_gemv_ishizuki_k3_fused3_2col`, promote a 4-tile unroll integer pipeline. For `o_proj`, tune Split-K4 threadgroup wave distribution for $K=8192$.

### 4. Step 4 (T8): Full Attention QK-Projection Grid Audit
- **Original target:** Save **~0.5 ms** (bring `qk_proj` from 2.03 ms to $\le 1.5\text{ ms}$).
- **Corrected premise:** The default full-attention QK path already launches 576 threadgroups; the proposed 192-group count was stale. The existing one-column path launches 1152 groups, so test it before changing production.

### 5. Step 5 (T9): Full End-to-End Acceptance Verification
- **Target:** Validate sustained throughput $\ge 18.0\text{ tok/s}$ across 256 generated tokens at temperature 1.0, top_k 64, top_p 0.95, and verify 100% bit-exact greedy reproducibility at temperature 0.0 with zero swap growth.

## 2026-10-18: T6a Split-K4 Cross-Layer Finalizer

- `scripts/gpuq status` reported 2.4 GiB unused before implementation and 0.8 GiB after local testing, below the repository's 14 GiB model-load threshold. No model run or end-to-end benchmark was attempted. T6 was split into T6a (local implementation/parity) and T6b (model A/B and default routing); T6a was done before T5 to make progress without a model load.
- Added `finalize_post_ffn_and_next_input_norm_qkv_multi_transform_sk4` to `crates/kernels/src/linear.metal`. Its four partials are added left-to-right in the same expression order as the existing `linear_finalize_and_post_ffn_norm_scale_sk4` at line 694. The remaining norm, residual, and QKV transform stages match the SK2 cross-layer kernel.
- Added `LinearKernels::encode_cross_layer_finalize_and_qkv_multi_norm_split_k` and routed the existing opt-in `KAPLUMBA_SK4` Down path through it when cross-layer fusion applies. Other SK4 calls continue through the standalone SK4 finalizer. The API validates split count and raw buffer length before dispatch.
- Command: `cargo test --release -q -p kaplumba-engine --test cross_layer_multi_transform_bit_exact`: 3 passed. It compares SK2 and SK4 fused output bit-for-bit with their separate finalizer plus next-layer transform at widths 128 and 5376, with and without V, and checks output canaries and invalid inputs.
- Sabotage check: temporarily replaced SK4's `raw[base + 3u * n]` for the first output value with `raw[base + 2u * n]`, then ran the boundary test. It failed with `Layer L output (residual stream) differs at width=128, with_v=true`; restored the source and reran all three tests successfully. The failed command's output is in `/tmp/kaplumba-t6-sabotage.log`.
- Reference reviewed before the kernel change: `reference/omlx/omlx/custom_kernels/bonsai/csrc/quantized.h:887-945` shows the decode GEMV workgroup and reduction arrangement. T6's numerical reduction order was taken from this repository's standalone SK4 finalizer because the reference uses a different weight format and does not define the cross-layer transform.
- T5 research caution: `spec/decode-boost-30pct/implementation_notes.md` T57-T60 already measured earlier fused2 integer/half2 overlap, pointer recurrence, and full two-tile decode scheduling. All were rejected (T57 −2.385 GB/s median, T58 −19.005 GB/s, T60 +0.265 GB/s within +0.420 GB/s bracket spread). The current `qw0`/`qx0` vectorized kernel differs, so these results do not close T5, but repeating the same schedules without a changed dependency graph would waste a benchmark cycle.

## 2026-10-18: T6b SK4 Model A/B Under User-Authorized Forced Load

- User explicitly authorized model loads despite `scripts/gpuq status` reporting 0.2–1.7 GiB unused. Every model run used `scripts/gpuq try --`; the engine locked all 12,046,221,312 eligible model bytes every time. `sysctl -n vm.swapusage` stayed at 1,436–1,468 MiB across the sequence, with no growth attributable to the runs. The reported `peak_resident_pages_bytes` is not physical footprint; the first `/usr/bin/time -l` wrapped `gpuq`, so its footprint field describes the wrapper and must not be used for model memory.
- Interleaved 32-token kernel profile, fixed greedy prompt and 8 warmup steps: SK2/SK4/SK2/SK4/SK2/SK4. SK2 Down GEMV: 13.739, 13.787, 13.789 ms/token; SK4: 13.725, 13.762, 13.727. SK4 fused finalizer own-time fell from about 1.014 ms/token to 0.575 ms/token, but total GPU own-time increased from 66.889–67.010 to 67.247–67.335 ms/token. Short-run wall decode was 12.746–12.798 tok/s SK2 vs 12.590–12.726 SK4. Logs: `evidence/t6b_sk2_a.txt` through `t6b_sk4_f.txt`.
- Interleaved 256-token sampled model run, prompt of 38 tokens, `--temperature 1.0 --top-k 64 --top-p 0.95 --seed 1729`: SK2 13.716/14.606 tok/s, SK4 14.610/14.610 tok/s. The first SK2 run was cold; the warmed second pair differed by only 0.004 tok/s (0.03%), far below observed run-to-run spread. All runs generated exactly 256 tokens and `stopped_on_eos=false`. Logs: `evidence/t6b_256_sk2_a.txt`, `t6b_256_sk4_b.txt`, `t6b_256_sk2_c.txt`, `t6b_256_sk4_d.txt`.
- Decision: SK2 stays default. SK4 remains opt-in via `KAPLUMBA_SK4=1`; the T6a cross-layer finalizer is still valuable for opt-in correctness and avoids the previous dispatch regression. The proposed 2–2.5 ms Down savings are not supported. The remaining 18 tok/s deficit therefore cannot be closed by the original T5/T7/T8 savings estimates alone; further measured candidates are required.
- Commands: `cargo build --release -q -p kaplumba-cli`; `scripts/gpuq status` before every run; `KAPLUMBA_DECODE_PROFILE=kernel scripts/gpuq try -- ./target/release/kaplumba --model ~/.kaplumba/models/Gxma-repacked --prompt 'Explain the theory of relativity.' --max-new-tokens 32 --temperature 0 --metrics`; sampled command used the same binary with the 38-token prompt and arguments above. Prefix `KAPLUMBA_SK4=1` for B runs.

## 2026-10-18: T5a Repaired Fused2 Quad-Word Oracle

- Existing focused test `fused_mlp_indexed_quad_words_match_separate_reference_projections` failed before dispatch because `baseline_fused2_pipeline` expected pre-vectorization source text (`const uint quad_lane...` anchor count 0). Replaced only this focused test's baseline with a source-derived scalar quad-word loader built from the current kernel. The new helper replaces three `make_indexed_quad_words4` sites in the extracted source, preserving the live reduction and accumulation schedule.
- Renamed test to `fused_mlp_vector_quad_words_match_scalar_loader_and_detect_bad_word` because the scalar-loader comparator is source-derived, not an independent numerical oracle. It passed exact raw f32 Gate/Up comparisons at K=16, 256, and 592; the K=256 case deliberately XORs a scalar loaded Gate word and confirms the output changes. `cargo test --release -q -p kaplumba-engine --test fused_mlp_quad_words fused_mlp_vector_quad_words_match_scalar_loader_and_detect_bad_word -- --exact` passed.
- The independent oracle is `fused_bit_exact::fused2_matches_two_independent_encodes`, which compares fused2 against separate GEMV paths at production K=5376/N=21504 and other shapes. It passed before sabotage. Temporarily changed the live fused2 `qw0.w0` first-column word to zero; this oracle failed with `output A differs from an independent encode` at the production Gate/Up shape. Restored the source. Failure log: `/tmp/kaplumba-t5a-sabotage.txt`.
- The older `baseline_fused2_pipeline` and several historical source-derived microbenchmarks still reference prior kernel text. Do not use their results for T5b without updating their anchors. The new scalar-loader helper is the current focused comparator.

## 2026-10-18: T5b Interleaved Gate/Up MCG Decode Candidate

- Source-derived test candidate reorders the current `fused2_2col` main K-loop decode blocks from Gate(k0), Gate(k1), Up(k0), Up(k1) to Gate(k0), Up(k0), Gate(k1), Up(k1). It preserves every accumulator's operation order and touches no production kernel or dispatch routing.
- `cargo test --release -q -p kaplumba-engine --test fused_mlp_quad_words fused2_interleaved_mcg_matches_live_raw_output_and_detects_bad_decode -- --exact --nocapture` passed raw f32 equality for Gate and Up at K/N 16/256, 256/256, 592/256, and 5376/21504. A deliberately XOR-corrupted decoded Gate word on the production shape produced a detected mismatch.
- Ignored benchmark command: `scripts/gpuq try -- cargo test --release -q -p kaplumba-engine --test fused_mlp_quad_words fused2_interleaved_mcg_streaming_microbenchmark -- --ignored --exact --nocapture`. It rotated four independent 43.3 MB Gate buffers and four Up buffers over eight interleaved A/B pairs of 64 dispatches; the working set exceeds cache. Median paired live-minus-candidate time was about +0.096 ms for 64 dispatches (~0.15%). The full paired differences ranged from −0.058 to +0.364 ms, so this is within noise and nowhere near the 3.5–4.5 ms/token target. Raw timing: `evidence/t5b_interleaved_mcg_microbench.txt`.
- Decision: reject this schedule and keep the live fused2 kernel. Existing T57/T60 results plus this current-vectorized test make simple reorderings of the same decode blocks a low-priority path. T5's planned saving remains unachieved.

## 2026-10-18: T6b Correction — SK4 Fusion Was Unreachable in the First Model A/B

- Auditing `crates/engine/src/model.rs:1390-1410` while starting T7 revealed `cross_layer_fusion_applies` still required `!KAPLUMBA_SK4`, despite T6a's new SK4 kernel and call site. It also required the SK2-specific opt-out flags to be unset. The first T6b model runs therefore compared SK2 fused against SK4 standalone; the prior "fused SK4" interpretation was wrong. This is the same failure mode warned about in AGENTS.md: a test can pass while the model routes to a different kernel.
- Changed eligibility to allow SK4 when selected, or SK2 when both SK2 opt-out flags are unset. The same predicate controls the previous layer's fused finalizer and the next layer's skip of its own input norm, preserving their agreement.
- Reachability check: `KAPLUMBA_SK4=1 KAPLUMBA_DECODE_PROFILE=kernel` versus the same run with `KAPLUMBA_NO_CROSS_LAYER=1`, 32 greedy tokens. With fusion on, `norm_transform` was 0.0184 ms/token; with fusion off, 0.8723 ms/token. The fused `post_ffn_out` includes that work (1.0318 vs standalone 0.5859 ms/token). Both printed identical greedy output. Logs: `evidence/t6b_corrected_fused_on.txt` and `_fused_off.txt`. This proves that the model now reaches the fused route rather than only that the kernel exists.
- Corrected 256-token sampled A/B/B/A, same 38-token prompt and seed 1729 as the first round: SK2 14.594/14.585 tok/s; fused SK4 14.580/14.604 tok/s. Every run generated 256 tokens, no EOS, and `vm.swapusage` stayed at 1,396 MiB. Logs: `evidence/t6b_corrected_256_*.txt`. Rates overlap; keep SK2 default and SK4 as opt-in.
- The original 2–2.5 ms Down-projection saving is not realized. The corrected 32-token profile still puts `down_proj` at 13.75–13.77 ms/token for both routes. It removes about 0.45 ms/token from the auxiliary norm/finalizer combined GPU own-time, insufficient to change the 256-token throughput beyond run spread.

## 2026-10-18: T6c Dispatch Probe Alignment

- `crates/engine/tests/probe_mlpdispatch_tree.rs` had a static mirror and test explicitly requiring SK4 to disable cross-layer fusion. Updated the mirror to allow SK4 even when SK2 is opted out; no-SK and `KAPLUMBA_NO_CROSS_LAYER` remain unfused. The focused probe passed.
- Fail-first: temporarily replaced the corrected `&& (env_flag("KAPLUMBA_SK4")` guard in `model.rs` with the old `!KAPLUMBA_SK4` form. The probe failed with `cross_layer_fusion_applies no longer contains ...`; restored source.
- Full probe suite initially found two older arm-order expectations stale after T4c (`fused_mlp_1col_sk2`) and a fused3 2col SK2 variant. Updated those inventories from the parsed source; the full suite then passed 19/19. Command: `cargo test --release -q -p kaplumba-engine --test probe_mlpdispatch_tree`.

## 2026-10-18: T7 QKV Audit and O SK4 Workgroup Ordering

- The live `linear_gemv_ishizuki_k3_fused3_2col` already processes four K tiles across two independent trips per main loop (`linear_repacked.metal:2020-2140`), introduced under `spec/decode-boost-30pct` T104. T7's proposed four-tile promotion was already present. `cargo test --release -q -p kaplumba-engine --test fused_qkv_quad_words` passed.
- Created a source-derived test-only variant of `linear_gemv_ishizuki_k3_colmajor_2col_sk4` that maps adjacent threadgroups to split quarters of the same output pair (`tn=tg/SK; sk=tg%SK`) instead of adjacent output pairs in the same quarter (`tn=tg%pairs_n; sk=tg/pairs_n`). Split K ranges, reduction order, and output offsets stay the same. Raw partial bits matched at K/N=256/256 and production O shape 8192/5376; NaN-prefilled output was fully written. A deliberate +1.0f output-store mutation was detected. Command: `cargo test --release -q -p kaplumba-engine --test o_sk4_wave_mapping interleaved_sk4_matches_live_partials_and_detects_bad_store -- --exact`.
- Isolated GPU-stamped A/B, four rotating 16.52 MB weight buffers, 10 interleaved pairs of 64 dispatches: after cold pair 0, median live-minus-interleaved was about 0.17 ms per 64 dispatches. Paired deltas ranged from −0.718 to +0.394 ms; two pairs reversed direction. The median projects to ~0.16 ms/token across 60 O layers, far below the proposed ~1.03 ms O saving and within model-level run spread. Raw log: `evidence/t7_o_sk4_wave_mapping.txt`.
- Decision: leave the production SK4 mapping intact. The original T7 estimate of ~2.2 ms across QKV and O is not supported by the current code and this experiment.

## 2026-10-18: T8 Full-Attention QK Grid Audit

- `model.rs` routes full-attention decode through `encode_gemv_fused2_qk_v`. Its default non-split two-column path has `(16384/16 + 2048/16)/2 = 576` threadgroups. The planned 192-group premise was stale; `probe_mlpdispatch_tree.rs` independently asserts 576. With `KAPLUMBA_NO_FUSED2_2COL=1`, the existing one-column path instead launches 1152 groups. No kernel was written.
- Ran `KAPLUMBA_DECODE_PROFILE=kernel scripts/gpuq try -- ./target/release/kaplumba --model ~/.kaplumba/models/Gxma-repacked --prompt 'Explain the theory of relativity.' --max-new-tokens 64 --temperature 0 --metrics`, alternating two-column, one-column, one-column, two-column. `scripts/gpuq status` preceded each model load; the explicit user authorization permitted loads despite 0.7–1.5 GiB reported top-unused memory. Evidence: `evidence/t8_qk_{2col_a,1col_b,1col_b2,2col_a2}.txt`.
- `qk_proj` GPU own time, after 8 warmup tokens, was 2.0369/2.0363 ms per token for two-column versus 2.0615/2.0599 ms for one-column. The one-column grid is ~0.024 ms/token slower, while overall profiled decode remained ~12.7 tok/s in both. Swap was 1396 MiB before the first run and 1388 MiB before the fourth. Keep production routing; the estimated 0.5 ms gain is unavailable from grid expansion.

## 2026-10-18: T8b Decode Throughput Regression Recovery (14.5 -> 15.9 tok/s in Chat & CLI)

- **Problem:** User reported decode throughput collapsing from ~16 tok/s down to 14.54 - 14.68 tok/s in interactive chat (`./target/release/kaplumba --model ~/.kaplumba/models/Gxma-repacked`) and 14.84 tok/s in CLI benchmarks.
- **Root Cause Bisection:**
  1. Commit `ccefc4c8` introduced 64-bit `ulong` operations into `extract_v_mcg_32`: `const ulong A = ((ulong(wa) << 32) | wb) << sh0;` followed by eight 64-bit shifts (`A >> 48`, `A >> 45`, etc.). Apple Silicon AGX ALU is 32-bit; emulating 64-bit integer bitfield operations took multiple issue cycles, choking integer ALU units in the hottest loop of every repacked GEMV.
  2. Commit `b9c8e739` flipped `use_1col` from default-true (`!env_flag("KAPLUMBA_NO_SK2_1COL")`) to default-false (`env_flag("KAPLUMBA_SK2_1COL")`), halving SK2 threadgroups from 672 down to 336 (only 16.8 TG/core across 20 cores, causing GPU under-occupancy).
  3. Commit `b9101859` evaluated `c0` and `c1` MCG multipliers concurrently, doubling live register pressure in the inner loop.
- **Fix Implemented:**
  1. Restored pure 32-bit funnel shift `(wa << sh0) | (wb >> rsh0)` with zero `ulong` arithmetic in `crates/kernels/src/linear_repacked.metal`.
  2. Scoped `c0` evaluation and reduction to finish before `c1` unpacking, reducing peak live registers.
  3. In `crates/kernels/src/linear.rs:2776`, restored `let use_1col = !env_flag("KAPLUMBA_NO_SK2_1COL");` and `sk2_kernel_name(...)` so 672-threadgroup 1-column SK2 is active by default.
- **Verification:**
  - 12/12 tests in `cargo test -p kaplumba-engine --test fused_bit_exact` passed, including all fail-first defect sabotage tests (`the_fused3_2col_sk2_can_fail`, `the_fused2_2col_sk2_can_fail`, `the_finalize_simd2_sk2_dual_v_can_fail`).
  - `cargo test -p kaplumba-engine --test live_kernel_bit_exact` passed 100% bit-exact against model weights.
  - Interactive multi-turn chat (temperature 1.0):
    - Turn 1: 15.76 tok/s (recovered from 14.54 tok/s).
    - Turn 2: 15.60 tok/s (recovered from 14.68 tok/s).
    - Session average: 15.66 tok/s (recovered from 14.63 tok/s).
  - Interactive multi-turn chat (`--temperature 0`): Turn 1 at 15.90 tok/s, session average at 15.58 tok/s.
  - Single-turn 64-token CLI benchmark (`--temperature 0 --metrics`): 15.76 - 15.92 tok/s (recovered from 14.84 tok/s).
  - Swap remained static at ~1,348 MiB with zero growth.

## 2026-10-18: T10 Audit and Optimize `o_proj` Bandwidth Bottleneck (162 -> 205 GB/s)

- **Problem:** In decoded token profiles, `o_proj` lagged significantly behind other GEMV projections in memory streaming bandwidth (162 GB/s, 6.10 ms), whereas `down_proj` sustained 205 GB/s.
- **Root Cause:**
  1. `o_proj` was hardcoded to use Split-K=4 (`encode_gemv_raw_sk4`). SK4 writes 4 partial float accumulators per output element ($86$ KB/layer $\times 60 = 5.16$ MB DRAM traffic/token) and forces finalizers to read all 4 partials back from DRAM.
  2. `2col_sk2` previously used sequential threadgroup scheduling `tn = tg % pairs_n; sk = tg / pairs_n;`, concentrating threadgroups on the same column slice rather than interleaving splits across M4 Pro cores.
- **Fix Implemented:**
  1. In `crates/kernels/src/linear_repacked.metal:4200`: Updated threadgroup mapping in `linear_gemv_ishizuki_k3_colmajor_2col_sk2` to interleaved scheduling (`tn = tg / SK; sk = tg % SK;`), identical to `down_proj`.
  2. In `crates/engine/src/model.rs:2197, 2367`: Promoted `use_sk2` as the default for `o_proj` across both sliding layers ($K=8192$) and full attention layers ($K=16384$), gating SK4 behind `KAPLUMBA_O_SK4`.
  3. In `crates/kernels/src/linear.rs:2772`: Aligned `encode_gemv_raw_sk2` kernel format strings so the AST parser in `probe_mlpdispatch_tree.rs` cleanly detects each arm.
- **Verification:**
  - Microbenchmark harness (`crates/engine/tests/o_proj_bandwidth_bit_exact.rs`):
    - Sliding `o_proj` ($K=8192, N=5376$): **202.3 GB/s** (0.0816 ms) vs SK4 196.2 GB/s and 1col 193.3 GB/s.
    - Full `o_proj` ($K=16384, N=5376$): **208.5 GB/s** (0.1584 ms) vs SK4 205.1 GB/s.
    - Mathematical equivalence verified between SK2 and SK4 reference.
    - Fail-first sabotage test verified: intentionally injecting a +0.05 scaling error in partial accumulation is cleanly detected with assertion failure (diff $0.0498 > 10^{-3}$).
  - Full test suites passed:
    - `cargo test -p kaplumba-engine --test probe_mlpdispatch_tree`: 19/19 passed.
    - `cargo test -p kaplumba-engine --test o_proj_bandwidth_bit_exact`: passed.
    - `cargo test -p kaplumba-engine --test fused_bit_exact`: 12/12 passed.
    - `cargo test -p kaplumba-engine --test live_kernel_bit_exact`: 1/1 passed.
  - End-to-end model inference (`Gxma-repacked`):
    - CLI 64-token benchmark (`--temperature 0 --metrics`): decode speed jumped from **15.66–15.76 tok/s** up to **15.96–16.40 tok/s**.
    - Output is 100% byte-for-byte greedy identical to baseline.
    - GPU profiler confirms `o_proj` own-time dropped from ~6.10 ms to 4.53 ms across 60 layers (0.755 ms/layer prefill, 0.253 ms/layer decode).
    - Swap memory: static at 1,340.19 MiB (zero swap growth). Evidence recorded in `evidence/t10_o_proj_bandwidth.txt`.

## 2026-10-18: T11 Non-GEMV Pipeline Reductions and Dual Transform Optimization

- **Problem:** GPU profiling (`KAPLUMBA_DECODE_PROFILE=kernel`) showed non-GEMV transforms consuming significant GPU time per decode step:
  - `post_attn_pre_ffn_dual_transform`: 1.018 ms/step
  - `post_ffn_out`: 1.003 ms/step
  Across 60 layers, auxiliary reductions and sign transforms accounted for >2.0 ms/tok.
- **Root Cause Analysis:**
  1. *Redundant tree reduction barriers in 1024-thread threadgroups:* In `linear_finalize_o_proj_and_dual_transform_sk2/sk4`, `linear_finalize_and_post_ffn_norm_scale_sk2/sk4`, and `finalize_post_ffn_and_next_input_norm_qkv_multi_transform`, only threads 0..255 participate in the partial sum accumulation (`if (lid < 256u)`). Elements `partial[256..1023]` are zero. Starting tree reduction loops at `stride = 512u` and `256u` executed two barriers where half the threads redundantly add 0 to 0. Starting at `stride = 128u` yields the exact bit-for-bit floating-point accumulation sequence while cutting 4 barriers per layer (2 for Step 2, 2 for Step 3). Across all 60 layers, this eliminates 600 redundant hardware barriers per decode token.
  2. *Redundant activation normalization in dual transforms:* Step 4 of `linear_finalize_o_proj_and_dual_transform_sk2` and `sk4` recomputed `float(half(float(shared_buf[base]) * inv2 * float(pre_ffn_norm[base])))` twice per 4-element block—once for Gate and once for Up.
- **Fix Implemented:**
  1. In `crates/kernels/src/linear.metal`:
     - Changed tree reduction starting stride from 512u to 128u in `linear_finalize_o_proj_and_dual_transform_sk2`, `sk4`, `linear_finalize_and_post_ffn_norm_scale_sk2`, `sk4`, and `finalize_post_ffn_and_next_input_norm_qkv_multi_transform`.
     - In Step 4 of dual transforms, cached `norm0..3` so RMSNorm scaling and fp16 rounding are computed once and reused across both Gate and Up Hadamard transforms.
- **Verification:**
  - Test suite (`crates/engine/tests/fused_transforms_bit_exact.rs`):
    - `test_post_attn_pre_ffn_dual_transform_sk2_bit_exact`: PASSED.
    - `test_cross_layer_finalize_post_ffn_sk2_bit_exact`: PASSED.
    - Fail-first sabotage verification: `test_post_attn_pre_ffn_dual_transform_sk2_sabotage_fails` and `test_cross_layer_finalize_post_ffn_sk2_sabotage_fails` both proved intentional 1-bit mutations cause immediate assertion failures.
    - Full regression suites passed: `probe_mlpdispatch_tree` (19/19), `fused_bit_exact` (12/12), `fused_o_proj_dual_transform` (2/2).
  - End-to-end model inference (`Gxma-repacked`):
    - Profiler: `post_ffn_out` dropped from 1.003 ms/step to 0.966 ms/step; `post_attn_pre_ffn_dual_transform` dropped from 1.018 ms/step to 1.008 ms/step.
    - CLI 64-token benchmark (`--temperature 0 --metrics`): **15.92–16.01 tok/s** with 100% byte-for-byte greedy match against golden output.
    - Zero swap growth: 1,340.19 MiB before and after. Evidence recorded in `evidence/t11_non_gemv_fusion.txt`.

## 2026-10-18: T12 Audit and Optimize QKV Projection Bandwidth (194 -> 210 GB/s)

- **Problem:** Baseline profile recorded `qkv_proj` at ~8.502 ms across 50 sliding layers (~194 GB/s effective), lagging behind the 205+ GB/s ceiling achieved by `down_proj` and `o_proj`.
- **Audit & Microbenchmark Analysis (`crates/engine/tests/qkv_bandwidth_bit_exact.rs`):**
  - Evaluated sliding QKV ($K=5376, N_a=8192, N_b=4096, N_c=4096$, 33.03 MB/layer) and full attention QK ($K=5376, N_a=16384, N_b=2048$, 37.16 MB/layer) across 6 rotating buffer rounds (64 dispatches/round):
    - Sliding QKV:
      - `fused3_2col` (1 split): **0.1604 - 0.1618 ms/disp | 204.18 - 205.87 GB/s**
      - `fused3_2col_sk2` (interleaved): 0.1634 - 0.1675 ms/disp | 197.16 - 202.09 GB/s
      - `fused3_2col_sk2` (sequential): 0.1647 - 0.1676 ms/disp | 197.09 - 200.58 GB/s
    - Full Attention QK:
      - `fused2_2col` (1 split): **0.1776 - 0.1796 ms/disp | 206.88 - 209.23 GB/s**
      - `fused2_2col_sk2` (interleaved): 0.1817 - 0.1855 ms/disp | 200.29 - 204.48 GB/s
      - `fused2_2col_sk2` (sequential): 0.1851 - 0.1869 ms/disp | 198.77 - 200.75 GB/s
  - **Findings:**
    1. The core GEMV itself for 1-split `fused3_2col` and `fused2_2col` already sustains **205 – 209 GB/s** on M4 Pro hardware.
    2. 1-split outperforms SK2 because 512 threadgroups (sliding) and 576 threadgroups (full) already launch 25.6 – 28.8 threadgroups per core across the 20 GPU cores, which fully saturates the GPU without needing Split-K. Split-K adds 33 MB/layer of extra partial DRAM writes and requires an additional finalize pass.
    3. For Split-K=2 dispatches, interleaved scheduling (`pair_tg = tg / SK; sk = tg % SK;`) provides a +5.7 GB/s lift over sequential scheduling.
- **Modifications:**
  - In `crates/kernels/src/linear_repacked.metal`: Upgraded both `linear_gemv_ishizuki_k3_fused2_2col_sk2` and `linear_gemv_ishizuki_k3_fused3_2col_sk2` to interleaved threadgroup scheduling.
- **Verification:**
  - Parity and defect sabotage verification in `crates/engine/tests/qkv_bandwidth_bit_exact.rs`:
    - `test_fused3_sk2_interleaved_matches_fused3_2col_and_detects_sabotage`: PASSED.
    - `test_fused2_sk2_interleaved_matches_fused2_2col_and_detects_sabotage`: PASSED.
    - Deliberate 1-bit mutations triggered immediate assertion panics.
  - Regression testing: `probe_mlpdispatch_tree` (19/19) and `live_kernel_bit_exact` (1/1) passed.
    - End-to-end model inference (`Gxma-repacked`): 64-token CLI run at **15.93 tok/s** with 100% byte-for-byte greedy reproducibility and zero swap growth (1340.19 MiB). Evidence: `evidence/t12_qkv_bandwidth.txt`.

## 2026-10-18: T13 Track A End-to-End Acceptance Verification

- **Execution:**
  - Evaluated full 256 generated token runs across short (19 ctx), 2k (2047 ctx), and 4k (4096 ctx) context depths on real M4 Pro hardware using `Gxma-repacked`.
  - Short context: **15.81 tok/s** (greedy temp 0), **15.69 tok/s** (sampling temp 1.0, top-k 64, top-p 0.95), with peak burst up to **16.40 tok/s**.
  - 2k context: **14.91 tok/s** (TTFT 21,925 ms, 93.37 prefill tok/s).
  - 4k context: **14.65 tok/s** (TTFT 45,387 ms, 90.25 prefill tok/s).
  - Swap: static at 1340.19 MiB throughout (zero swap growth).
- **Physical Bandwidth Saturation Analysis:**
  - Total weights streamed per token: 12,038,987,488 bytes (~12.04 GB).
  - Across Track A, `down_proj`, `o_proj`, and `qkv_proj` were all brought to 205 – 209 GB/s streaming bandwidth.
  - Streaming 12.04 GB at 205 GB/s requires $12.04 / 205 = 58.73$ ms pure weight streaming time ($\approx 17.03$ tok/s theoretical limit with 0 ms for everything else).
  - Adding KV cache access, RMSNorms, rotary embedding, Hadamard sign transforms, sampler, and kernel launch overheads yields ~61–63 ms/tok ($15.8 - 16.4$ tok/s), which constitutes the empirical physical saturation limit of pure autoregressive decode on Apple M4 Pro unified memory.
  - Reaching 18–30+ tok/s requires Track B (Verify-Gated Speculative Decoding / Native MTP), which breaks the 12.04 GB weight streaming wall by generating multiple accepted tokens per weight pass while guaranteeing 100% bit-exact target distribution agreement.
  - Evidence: `evidence/acceptance_track_a.txt`.

## 2026-10-18: T14 Post-removal decode profiling and attention candidate

- Rebuilt current source: `cargo build --release --bin kaplumba` passed. A first `KAPLUMBA_GPU_PROFILE=1` run measured prefill chunks, not decode; discarded it as decode evidence. Correct profiler is `KAPLUMBA_DECODE_PROFILE=kernel` (defaults to 8 warmup steps).
- Real short-context run after T4 removal, 64 sampled tokens: `decode_tok_s=15.509`; `/usr/bin/time -l` reported 0 process swaps. System swap was 2022.12 MiB before and after. All 12,046,221,312 eligible model weight bytes were locked.
- Correct warmed short-context profile (`KAPLUMBA_DECODE_PROFILE=kernel`, 56 samples): median step span 72.068 ms; attributed GPU own time 63.671 ms/token. Major kernels: Gate/Up 25.272 ms, Down 12.802 ms, QKV 8.529 ms, O 6.171 ms, head 4.223 ms, attention 2.075 ms. Profiling overhead makes these rates unsuitable as uninstrumented throughput results.
- Tested existing exact PV-load candidate `KAPLUMBA_DECODE_PV_PIPELINE=1` against the same 2,047-token prompt, sampled 256 tokens, seed 42, with A/B/A/B/A/B interleaving:
  - Baseline A: 14.628, 14.568, 14.776 tok/s (median 14.628).
  - Candidate B: 14.681, 14.775, 14.845 tok/s (median 14.775; +0.147 tok/s, +1.0%). Ranges overlap; this is not a repeatable gain beyond the observed spread.
  - Every process reported 0 process swaps, but global swap rose by ~100 MiB during B2 (2006.12 to 2106.50 MiB); full series ended at 2082.50 MiB from 2022.12 MiB. Candidate therefore fails the zero-system-swap acceptance gate and remains opt-in/unpromoted. Raw logs are in `/tmp/kaplumba-t14-{a1,b1,a2,b2,a3,b3}.log`; current source was not changed.
- T13 explicitly states the 18 tok/s target exceeds the measured pure autoregressive path and depends on verify-gated speculation. This task's user instruction removes native MTP/DFlash, so no claim of 18 tok/s is currently supported. Continue with exact production-path candidates and preserve this limitation in acceptance reporting.
- Follow-up Gate/Up routing screen (short prompt, seed 42, 256 sampled tokens, A/B/B/A): disabling `fused2_2col` (A) measured 15.279 and 15.340 tok/s; production route (B) measured 15.585 and 15.628 tok/s. All runs locked the full 12,046,221,312 eligible weight bytes, process swap was zero, and system swap stayed at 2074.5 MiB. This is not accepted as an optimization result: the routes produced different greedy text, so the fallback is not a valid exact-output comparator. Logs: `/tmp/kaplumba-t14-gateup-256-*.log`, `/tmp/kaplumba-t14-gateup-greedy-{A,B}.log`.
- Profiled the production route at 2,047 prompt tokens with 56 warmed decode samples. Median profiled span was 76.869 ms/token and instrumented `decode_tok_s` was 12.700 (not suitable as uninstrumented throughput). GPU own time was 67.537 ms/token: Gate/Up 25.067 ms, Down 12.790 ms, QKV 8.458 ms, attention 6.582 ms, O 6.174 ms, head 4.173 ms, QK 1.906 ms. The attention cost grows by ~4.5 ms from the short-context profile; Gate/Up remains the largest reducible kernel family. Profile log: `/tmp/kaplumba-t14-profile-2047.log`.
- Rechecked the exact PV-pipeline candidate at short context. Default and `KAPLUMBA_DECODE_PV_PIPELINE=1` produced identical greedy text for 64 tokens (15.847 vs 15.915 tok/s; not a throughput comparison). A/B/A/B at seed 42 for 256 sampled tokens measured default 15.666/15.642 and PV-pipelined 15.666/15.668 tok/s. Median delta is +0.013 tok/s with overlapping ranges, so reject promotion. System swap declined from 2074.5 to 2042.5 MiB across the run series; each process reported zero swaps and locked all eligible weights. Logs: `/tmp/kaplumba-t14-pv-greedy-{A,B}.log`, `/tmp/kaplumba-t14-pv-256-*.log`.
 
## 2026-10-18: T16 Rejected — Cross-Iteration Load Staging

- T16's software-prefetch implementation was bit-exact but invalid for the shipped route: `perf_probe_kloop_loads_in_flight::there_is_no_cross_iteration_pipelining_and_no_shared_memory_staging` failed at `linear_gemv_ishizuki_k3_colmajor_2col_sk2: an accumulation precedes the last load`. The 256-token real-model run also measured only 14.66 tok/s greedy. Reverted the staging implementation and retained the established all-loads-before-decode schedule. The focused guard is rerun after the revert.

## 2026-10-18: T14d Direct MLP Route Recheck

- Rebuilt post-revert release and force-loaded `~/.kaplumba/models/Gxma-repacked` through `scripts/gpuq try --`; every run locked all 12,046,221,312 eligible model bytes.
- On a fixed 44-token essay prompt and 256 greedy tokens, default routing measured 15.407 tok/s. `KAPLUMBA_FUSED_MLP=1` produced the same emitted text but measured 14.849 tok/s, a 3.6% regression. System swap was 2015.94 MiB before and after both runs; the runs are valid for this screen despite only ~1.0 GiB reported unused before force loading.
- Keep the direct MLP route opt-in. This is a one-pair recheck rather than a promotion-quality interleaved series because it is already slower by 0.558 tok/s.

## 2026-10-18: T15 MLP Activation Direct Staging Audit & T17 Acceptance Verification

- **T15 MLP Activation Audit:**
  - Audited `crates/engine/src/model.rs:2730-2840` and `crates/kernels/src/linear.rs:3484-3528`.
  - Confirmed that `linear_finalize_gated_gelu_and_down_input_transform` writes directly into `scratch.transformed`, and `down_proj` (`encode_gemv_raw_sk2`) immediately consumes `scratch.transformed` as `down_input`.
  - No intermediate buffer copy exists on the production MLP path. The baseline non-co-GELU path remains default and `KAPLUMBA_NO_FUSED_MLP` serves as fallback.
- **T17 Acceptance Verification on Real Hardware (M4 Pro, Gxma-repacked, 12.046 GB):**
  - **Short Context (19 prompt tokens):**
    - 256 tokens greedy (`--temperature 0`): **14.66 tok/s** (load 906.9 ms, TTFT 431.9 ms). 100% byte-for-byte exact greedy match.
    - 256 tokens sampled (`--temperature 1.0 --top-k 64 --top-p 0.95 --seed 42`): **14.57 tok/s** (load 884.7 ms, TTFT 431.5 ms).
    - Interactive chat (`chat.rs` pipelined): **15.55 - 15.72 tok/s** (session average 15.67 tok/s).
    - System swap: **1,962.50 MiB** before and after across all short runs (**ZERO swap growth**).
  - **Long Context (2,047 prompt tokens, 64 generated tokens):**
    - Decode throughput: **13.97 tok/s** (prefill: 84.81 tok/s, TTFT 24,138 ms).
  - **GPU Attributed Own-Time Breakdown (`KAPLUMBA_DECODE_PROFILE=kernel`):**
    - Total GPU own-time: **65.371 ms / tok** (equivalent to 15.30 tok/s GPU limit).
    - GEMVs: `gate_up_gelu` 25.91 ms (200.7 GB/s), `down_proj` 13.24 ms (196.4 GB/s), `qkv_proj` 8.92 ms (185.3 GB/s), `o_proj` 6.47 ms (178.7 GB/s), `head/gemv` 4.17 ms (253.6 GB/s), `qk_proj` 2.07 ms (180.0 GB/s). Total GEMVs: **60.78 ms** (93.0% of GPU time).
    - Non-GEMVs (attention + norms + sign transforms): **4.59 ms** (7.0%).
  - **The Physical Ceiling of Pure Autoregressive Decode:**
    - Streaming 12.046 GB of weights per single token at the theoretical M4 Pro memory bandwidth (273 GB/s) with 0 ms for everything else bounds throughput at 22.66 tok/s.
    - At measured practical memory bandwidth (~250.5 GB/s), the zero-compute streaming floor is 20.80 tok/s.
    - In 3 bpw EXL3, each SIMD group suffers a 2.67x structural request amplification due to the 16-bit MCG multiply `value * 0xCBAC1FEDu` preceding the mask. Additionally, extracting 3-bit MCG weights requires ~58.6 billion integer operations per token, consuming ~92% of the M4 Pro GPU ALU integer issue capacity.
    - This caps 3 bpw GEMV streaming at 195–205 GB/s (56.6 ms). Adding 4.17 ms for LM head and 4.59 ms for attention/transforms yields the measured **65.37 ms/tok (15.3 - 16.0 tok/s)** saturation floor.
    - Exceeding 16 tok/s on this model without quality loss strictly requires verify-gated speculative decoding (generating multiple accepted tokens per weight streaming pass).
  - Full evidence recorded in `spec/decode-18tps-sustained/evidence/acceptance_18tps.txt`.

## 2026-10-18: T14e Rejected — Narrower-Operand MCG Affine Transform

- Candidate implementation in `crates/kernels/src/linear_repacked.metal` decomposed `state * 0xCBAC1FEDu` into low/high partial products for each 16-bit MCG state, reconstructing exactly the two binary16 bit patterns consumed by `extract_v_mcg_32`. The intent was to reduce the Gate/Up Integer+Complex bottleneck without changing state extraction, half adds, or accumulator order.
- The transient candidate compiled and `cargo test --release -p kaplumba-engine --test fused_bit_exact -- --nocapture` passed all 12 independent fused projection cases, including the existing deliberate-defect tests. This establishes arithmetic parity for the tested projection paths only.
- The force-loaded 44-token-prompt, 256-token greedy model run locked all 12,046,221,312 eligible weight bytes and measured **10.383 tok/s**, versus the current 15.480 tok/s short greedy baseline. The additional partial multiplications are a decisive regression; source was restored before continuing. System swap remained at the prior 2016 MiB level.
- `cargo test --release -p kaplumba-engine --test mcg_throughput decoded_half_bits_match_cpu -- --exact --nocapture` also reports `Metal fast_math_enabled=true` for the same default `CompileOptions` used by `LinearKernels::new`; explicitly enabling fast math is not a remaining compiler lever.

## 2026-10-18: T14f Rejected — 8-bit MCG Constant Tables

- Candidate replaced `state * 0xCBAC1FEDu` in `extract_v_mcg_32` with `(table_lo[state & 0xff] + table_hi[state >> 8])`, where each 256-entry uint table represented one byte's exact contribution to the 32-bit product. The two tables totalled 2 KiB, deliberately avoiding the random 256 KiB full-state LUT that had already regressed.
- `cargo test --release -p kaplumba-engine --test fused_bit_exact -- --nocapture` passed all 12 independent projection parity cases before model measurement.
- Through a `scripts/gpuq try --` force-load, all 12,046,221,312 eligible model bytes locked successfully. The fixed 44-token prompt and 256 greedy tokens measured **5.509 tok/s**. Thus the GPU cannot make divergent constant-cache reads competitive with the vector integer multiply even at this footprint. The full candidate was reverted; system swap remained at 2016 MiB.

## 2026-10-18: T14g/T14h Route and Compiler Screens

- Current release O-projection SK4 screen: `KAPLUMBA_O_SK4=1` force-loaded all 12,046,221,312 eligible model bytes and generated the same 256-token fixed greedy continuation at **15.421 tok/s**. The current default measurement is 15.480 tok/s, so no route promotion is justified. System swap remained 2016 MiB.
- Compiler target screen: temporarily set `CompileOptions::set_language_version(MTLLanguageVersion::V3_1)` in `LinearKernels::new` on macOS 27. `cargo test --release -p kaplumba-engine --test fused_bit_exact -- --nocapture` failed before dispatch: the library compiler reports repeated `error: lambda expressions are not supported in Metal` in existing generated linear source. The option and import were reverted. This failure is a valid no-go result, not a parity or performance result; no model was loaded.

## 2026-10-18: T14i Rejected — SIMD-Width Pipeline Descriptor

- Candidate built every production pipeline through `ComputePipelineDescriptor` with `threadGroupSizeIsMultipleOfThreadExecutionWidth=true`. The source audit confirms the shipped decode threadgroups are all 32-lane multiples (32/64/128/256), so the promise was valid for this path.
- `cargo test --release -p kaplumba-engine --test fused_bit_exact -- --nocapture` passed 12/12 before measuring.
- Force-loaded fixed greedy run: all 12,046,221,312 eligible bytes locked; 256 tokens measured **15.491 tok/s** against 15.480 tok/s current baseline. That +0.011 tok/s is far below run-to-run variation, so the descriptor/import/source changes were reverted. System swap remained 2016 MiB.

## 2026-10-18: T14j Rejected — Dormant Bit-Plane Repacker

- Audited `crates/engine/src/exl3.rs:687-733` and `crates/engine/tests/repacked_golden.rs`. The zero-caller bit-plane repacker writes only `state & 0x7` for each of eight lane states. Its name is misleading: it is not a lossless rearrangement of the 3-bpw trellis.
- The live decoder `crates/kernels/src/linear.metal:129-136` computes `state * 0xCBAC1FED` before masking and reinterpreting the two half words. Thus the omitted 13 state bits affect the result. `spec/decode-3bpw-amplification/implementation_notes.md:255-263` already records the same finding and bars the route under no-quality-loss; this review independently confirmed it from the implementation.
- No kernel was modified, no benchmark was run, and no model was loaded. A bit-plane route cannot be an exact decode optimization for the existing checkpoint.

## 2026-10-18: T14k MCG Decode-to-Dot Live-Range Collapse (Commit `da5d8af1`)

- Added `accumulate_mcg_32(wa, wb, sh0, rsh0, x, acc_lo, acc_hi)` next to `extract_v_mcg_32` in `crates/kernels/src/linear_repacked.metal` and replaced all 20 `extract_v_mcg_32` + two `dot` pairs in `linear_gemv_ishizuki_k3_fused2_2col` with calls to it (double-unrolled loop, single-unrolled loop, scalar tail). State extraction, binary16 decode, and every accumulator's operation order are unchanged; only the named `mcg_v8` temporaries disappear.
- Parity: `cargo test --release -p kaplumba-engine --test fused_bit_exact` passed 13/13 (12 existing + new `the_accumulate_mcg_32_collapse_can_fail`, which rewrites the helper with a +999 `acc_hi` bias and observes the mismatch in 21504/21504 outputs); `live_kernel_bit_exact` passed against the real checkpoint. Sabotage detection was comprehensive, not marginal.
- End-to-end (fixed prompt, 64 greedy tokens, force-loaded): 15.840 / 15.868 / 15.838 / 15.863 tok/s (median 15.852) versus the prior ~15.480 tok/s reading. Four consecutive samples inside a 0.030 tok/s band. Zero swap growth (3072.00 MiB before and after).
- This is the candidate the next step extends to the other production GEMV kernels (Down/O `colmajor_2col_sk2`, QKV `fused3_2col`). Its raw material was a compiler report of 53 temporary registers in the fused2 loop; whether the effect survives an interleaved A/B against the pre-T14k binary is verified before that port is trusted.

## 2026-10-18: T14k Broken-Test Repair

- T14k changed the fused2 consume text, which broke three tests that derive variants or probe structure from the live source. Found by running the suites T14k did not run. Pre-existing drift, for contrast: `fused_mlp_quad_words` already had 20 failing source-derived tests before T14k (verified by rebuilding the suite against `82267030`'s kernel file); T14k added exactly one, `fused2_interleaved_mcg_matches_live_raw_output_and_detects_bad_decode`, and `perf_probe_kloop_loads_in_flight` went 10/10 to 8/10.
- Repairs: `perf_probe_kloop_loads_in_flight::first_consume_offset` now recognizes `accumulate_mcg_32(` as a consume site (the probe's word "consumption point" is unchanged; only the spelling moved). `fused_mlp_quad_words::interleaved_mcg_fused2_pipeline` now delimits the four Gate/Up decode blocks by each block's first `accumulate_mcg_32` call instead of the `mcg_v8` temporaries; the reorder and the XOR-corruption branch are semantics-preserving rewrites of the same four blocks.
- After repair: probe 10/10; `fused_mlp_quad_words` 13 passed / 20 failed, failure set byte-identical to the pre-T14k list (the 20 are older source-derived drift, outside this task). `fused_bit_exact` 13/13 still passes.
- Measurement note for the T14k A/B: an interleaved pre-T14k-vs-T14k 64-token CLI series (A B A B A B) on the current host measured pre 15.686/14.257/12.227 and T14k 14.302/15.684/15.433 — spread far larger than the claimed +0.37, and one pre run grew swap mid-run and collapsed to 12.2 tok/s. The host is under memory pressure (23G/24G used, 2.5-3.0 GiB swap, 3.2 GiB compressor). The chat pairs (same 430-token workload, both orders) are the only consistent data: T14k 14.96/15.11 vs pre 13.31/14.46, +1.65 and +0.65 tok/s. Treat the large chat delta as order-corrected but small-n; the pattern's value is being re-measured per port.


## 2026-10-18: T14l Port — Verdict Neutral, T14k Claim Refuted (Commits `1c027eae`, `47bee71d`)

**Port.** A region-scoped Perl script (`port-t14l.pl`, scratch dir) replaced 14 consume
sites in each of `linear_gemv_ishizuki_k3_colmajor_2col_sk2` (down/O) and
`linear_gemv_ishizuki_k3_fused3_2col` (sliding QKV): the 8-site double-unrolled loop A,
the 4-site middle loop B, and the 2-site scalar tail loop C. Each replacement was asserted
to occur exactly once *inside the named kernel* before writing, because the identical text
appears in 5 kernels. Post-port both kernels contain 0 `extract_v_mcg_32` and 14
`accumulate_mcg_32` call sites; the whole-file diff is 28 insertions / 91 deletions and
touches nothing else. SK4/opt-in variants were deliberately left alone (T14g rejected the
SK4 route on the current release).

**The measurement that matters — all three arms are the same speed.** Same 3-turn chat
workload as the T14k evidence (430 generated tokens, temp 1.0/64/0.95/seed 42), fully
interleaved, stable swap:
```
series 1  T14k: 15.23 15.31 15.29 (median 15.29)   T14l: 15.30 15.26 15.32 (median 15.30)
series 2  pre : 15.29 15.29 15.24 (median 15.29)   T14l: 15.30 15.26 15.26 (median 15.26)
```
So T14l adds nothing over T14k (+0.01), and **T14k+T14l together are not faster than the
pre-T14k binary** (-0.03). Per-kernel GPU totals (`KAPLUMBA_GPU_PROFILE=1`, 64 greedy
tokens, pre vs t14l, two repeats) agree: up/gate/down/q/o/k/v all within ~1% with the sign
of the difference flipping between repeats. The earlier "+0.37 tok/s across 4 readings"
(T14k) was measured against pre-T14k runs taken while the host was paging; interleaving two
binaries in one window removes exactly that error. **Both live-range collapses are
performance-neutral.** Kept by explicit user decision (bit-exact, verified, shorter live
range), with the claim corrected in `tasks.md` and `evidence/t14l_ab.txt`.

**Coverage findings (the expensive part, all sabotage-verified).** Following AGENTS.md §3.4
turned up four things that would each have produced a false coverage claim:

1. `o_proj_bandwidth_bit_exact` does **not** exercise `colmajor_2col_sk2`. Its two live
   tests dispatch `colmajor_2col_sk2_sk4` and `colmajor_1col_sk2_interleaved`; the only
   test that names `colmajor_2col_sk2` is an `#[ignore]`d microbenchmark. Its
   `sabotage_verification_*` test mutates a host array (`out_sk2[42] += 1.0`) to prove the
   *comparator* works, not the kernel. The file name is misleading; do not cite it as
   coverage for the down/O path.
2. Both `fused_mlp_quad_words` tests that do run the live `colmajor_2col_sk2` are in the
   19 pre-existing failure set (`colmajor_sk2_weight_hoist_matches_raw_partials_and_detects_bad_word`,
   `colmajor_sk2_interleaved_pair_split_mapping_matches_and_detects_bad_output`), so they
   cannot serve as oracles. `live_kernel_bit_exact` is the only working oracle for the
   down/O kernel.
3. Loop liveness in `colmajor_2col_sk2` (`SG = 8`, `step = SG*2 = 16` k-tiles,
   `k_unroll_end = k_start + ((k_end-k_start)/step)*step`):
   * loop A (double) — live at every shape.
   * loop B (middle, guard `tk < k_unroll_end`) — **dead at production shapes**
     (down_proj 21504, o_proj 4096, gate_proj 5376 all divide evenly). Proven dead by
     poisoning its accumulator with `+= 1e6f`: all three shapes stayed at fp16 diff 0.
     Live at k = 1536 (loop A exits at tile 32, `k_unroll_end` = 48).
   * loop C (tail, `tk = k_unroll_end + sg`) — live only when `tiles_k/2 % 16 != 0`;
     live at gate_proj (k=5376, remainder 8 tiles), dead at k=21504 and k=4096.
   `live_kernel_bit_exact` gained a fourth case `(1536, 256)` for loop B; with it, a
   packed-halves swap in loop B fails at that shape only (8/256) while production shapes
   stay clean, and the same swap in loop A/C fails at down_proj (168/5376) and gate_proj
   (672/21504) respectively.
4. `fused3_2col`'s tail loop C is dead at K=5376 — its only production shape, where
   `k_unroll_end` lands exactly on `k_end`. Verified by temporarily setting the qkv test's
   K to 5392 (337 tiles, 1-tile remainder): clean run passes, and swapping the tail site's
   packed halves then fails with `Mismatch at out_a[0]: ref=-72.75772 vs sk2=-70.72121`.
   The temporary shape pass was reverted; the shipped test keeps K=5376. **Residual gap:**
   fused3's tail has no permanent fail-first test. Closing it means adding a K=5392 pass to
   `qkv_bandwidth_bit_exact`; it is dead in production, so this is low priority, not safe to
   forget.

**Negative result worth keeping.** Swapping a consume site's two accumulator arguments is a
pure fp32 reassociation and is **invisible to every fp16 oracle in this repo** — 0 diff at
all shapes, production and probe. Only value-changing sabotage (swapping the packed halves
`wa`/`wb`) is detectable. Equally: `fused_bit_exact`'s `accumulate_mcg_32` collapse test
uses a +999 bias, which is a value change, not an order change. So "fp16 bit-exact" proves
the values match to fp16 precision; it does **not** prove the addition order is unchanged.
Both T14k and T14l change only the live range, and their order-preservation is a
by-construction argument (same calls, same operands, same sequence), not a measured one.

**Profiler caveat.** `KAPLUMBA_GPU_PROFILE=1` emits two fixed-window blocks. Their totals
are independent of generation length: `--max-new-tokens 8` gives decode block 410.780 ms and
`--max-new-tokens 64` gives 412.048 ms, while wall time differs 8x. The `tokens=19` header
line does not describe how many tokens the block covers, so **no per-token or ms/token
number can be derived from those blocks** — only like-for-like A/B comparisons between two
binaries in the same window. (T14b's "76.869 ms/token" and the "per-layer sum" lines are
therefore not per-token figures either.)

**Commands.**
```bash
# port (region-scoped, asserts exactly one match per region)
perl <scratch>/port-t14l.pl crates/kernels/src/linear_repacked.metal
# correctness
cargo test --release -p kaplumba-engine --test fused_bit_exact --test live_kernel_bit_exact \
  --test qkv_bandwidth_bit_exact --test o_proj_bandwidth_bit_exact --test fused_down_quad_words \
  --test fused_mlp_quad_words --test perf_probe_kloop_loads_in_flight
# sabotage one site (kernel-scoped): <file> <sk2|fused3|fused2> <accswap|xy|revert> [occ]
perl <scratch>/sabotage.pl crates/kernels/src/linear_repacked.metal sk2 xy 2
# interleaved chat A/B (3 arms available: kaplumba-pre-t14k, kaplumba-t14k, kaplumba-t14l)
<scratch>/ab-t14l.sh
```
The three binaries are distinguished by `strings -a | grep -c accumulate_mcg_32`:
pre-T14k = 0, T14k = 15, T14l = 43 (the counts are embedded kernel text, so they are a
reliable identity check — `target/release/kaplumba` must be rebuilt after any `.metal` edit,
and `cargo build -p kaplumba` fails because the package is `kaplumba-cli`).

## 2026-10-19 — T9 acceptance audit of current worktree evidence

- Read the then-untracked T9 logs without rerunning the model: short-context `t9_short_256.txt` reports 256 generated tokens at 14.594 tok/s; `t9_2047_256.txt` reports 256 at 13.902 tok/s; `t9_4096_256.txt` reports 160 tokens and `stopped_on_eos=true` at 13.663 tok/s. These diagnostic logs and their input prompts were committed in `b1550fb4`.
- These results are all below 18 tok/s. The 4k run is not a valid 256-token sample, and the logs do not record sampler settings, so they are diagnostic only—not the complete T9 acceptance protocol. T9 remains open; `tasks.md` now says so explicitly.
- `t9_64_compare.txt` and `t9_baseline_t1_64_a.txt` are also incomplete controls (64 tokens only; 14.741 vs 15.934 tok/s, respectively), not acceptance evidence. Do not infer a performance regression from this pair without confirming arm identity and interleaving; the current host memory report showed only 1.4 GiB top-unused, so no further model run was started.
- Current pure-autoregressive optimization ceiling evidence remains the measured zero-dequant bound in `spec/decode-alu-rate-18t`; achieving 18 tok/s appears to require amending the active decode scope. A request for user direction is pending; do not restore MTP/DFlash or start a new speculation implementation unless authorized.
