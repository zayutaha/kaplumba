# Implementation Notes: FFN Gate-Up GEMV & GELU Activation Fusion for Decode

Running log per `AGENTS.md §5`. Factual and dense.

## Baseline & Technical Context (2026-10-15)

- **Machine:** Apple M4 Pro (20 GPU cores, 273 GB/s peak, 24 GiB unified RAM).
- **Model:** `~/.kaplumba/models/Gxma-repacked` (EXL3 ~3.0 bpw weights, 6 bpw head, ~12.05 GB resident memory).
- **Baseline Decode Throughput:** ~15.0–15.3 tok/s (full 262,144 vocabulary, greedy and sampled).
- **Bottleneck Analysis:**
  - In a decode step, `gate_proj` + `up_proj` account for ~53 ms of GPU execution time (~40% of total layer time).
  - The current pipeline dispatches `linear_gemv_ishizuki_k3_fused2_2col`, writes 21,504 raw floats of `raw_gate` and 21,504 raw floats of `raw_up` to DRAM (172 KiB per layer = 10.3 MB per token), hits a command buffer dispatch boundary, and launches `linear_finalize_gated_gelu_and_down_input_transform` to read them back, apply Walsh/signs, compute GELU, and write `scratch.transformed`.
  - Fusion eliminates 60 kernel dispatches per token, eliminates 10.3 MB/token of DRAM traffic, and incorporates 4-lane `load_indexed_quad_words` word sharing.
- **Dimensional Constants:**
  - Gemma 4 31B: $K = 5376$, $N = 21504$.
  - Walsh transform block size: 128 elements ($4 \times 32$).
  - Number of 128-element blocks in $N = 21504$: $21504 / 128 = 168$ threadgroups.
  - Threadgroups per core on M4 Pro (20 cores): $168 / 20 = 8.4$ threadgroups per core.

## Task T1: Metal Kernel & Bit-Exact Parity Audit

- **Kernel:** `linear_gemv_ishizuki_k3_fused2_co_gelu` added in `crates/kernels/src/linear_repacked.metal:4065-4240`.
  - Grid: `(N / 128, 1, 1)` threadgroups, `(256, 1, 1)` threads per threadgroup (8 SIMD groups of 32 threads).
  - Word sharing: 4-lane `load_indexed_quad_words` across 32 lanes, cutting register quad loads in half.
  - Reduction: Threadgroup memory `red_g[128]` and `red_u[128]`.
  - Epilogue:
    1. First SIMD Walsh transform on `g0..g3` and `u0..u3`.
    2. Multiplication by `gate_signs` and `up_signs`.
    3. `float v = float(half(gelu_tanh_value(g) * u)) * float(down_input_signs)`.
    4. Second SIMD Walsh transform on `v0..v3`.
    5. Output written directly to `transformed`.
- **Unit Test:** `crates/engine/tests/fused_mlp_co_gelu.rs`
  - Directly compares fused kernel against baseline `encode_gemv_fused2_mlp` + `linear_finalize_gated_gelu_and_down_input_transform`.
  - Tested on $K=1024, N=256$, $K=1056, N=256$, and full Gemma 4 dimension $K=5376, N=21504$.
  - Clean pass: 0 differing bits across all 21,504 values.
- **Sabotage Verification (AGENTS.md §3.4):**
  1. *Unrolled Loop Corruption:* Corrupted `w0_g` with `word ^ 1u`. Test failed immediately with:
     `assertion left == right failed: K=1024 N=256: 256/256 raw FP16 values differed between baseline and fused candidate`.
  2. *Epilogue Scaling Corruption:* Corrupted `gelu_tanh_value(g0) * u0` to `gelu_tanh_value(g0) + u0`. Test failed immediately with:
  3. Reverted sabotage: Clean pass confirmed (`test fused2_co_gelu_matches_baseline_multi_dispatch ... ok`).

## Task T2: Runtime & Engine Integration

- **Kernel Wrapper:** Added `LinearKernels::encode_gemv_fused2_mlp_co_gelu` in `crates/kernels/src/linear.rs:3091-3138`. Dispatches `linear_gemv_ishizuki_k3_fused2_co_gelu` with 168 threadgroups of 256 threads.
- **Model Integration:** Wired into `TextModel::forward_layer` in `crates/engine/src/model.rs:2449-2530`:
  - Active when `decode && permutation_mode == 1 && gate_out == up_out && gate_out % 128 == 0 && rate == Integer(3)`.
  - Output buffer routed into `scratch.activated`, completely eliminating any write-after-read hazards with `scratch.transformed` while reading `x` across asynchronous threadgroups.
  - `down_proj` selects `down_input = &scratch.activated` when fused MLP is active, and `&scratch.transformed` when disabled.
  - Added fallback environment variable `KAPLUMBA_NO_FUSED_MLP=1`.
- **Build & Verification:** Clean release build with `cargo build --release --bin kaplumba`. Unit test `fused_mlp_co_gelu` passes with 0 bit differences.

## Task T3: End-to-End A/B Acceptance Benchmarking & Parity Audit

### Benchmark Runs on Apple M4 Pro (`Gxma-repacked`, 24 GiB RAM, 273 GB/s peak)

1. **Short Context:** `"Explain the theory of relativity in simple terms."` (22 prompt tokens, 64 generated tokens, temperature 0):
   - **Production Baseline (`fused2_2col` + finalize):**
     - Throughput: **15.187 tok/s** (decode), 48.435 tok/s (prefill), TTFT 454.4 ms.
     - Text: *"The theory of relativity is actually two theories by Albert Einstein: **Special Relativity** and **General Relativity**. To understand them simply, you have to start with one core idea: **Everything is relative to the observer.** There is no single "master clock" or "master ruler" for the entire universe."*
   - **Fused MLP Candidate (`fused2_co_gelu` via `KAPLUMBA_FUSED_MLP=1`):**
     - Throughput: **14.606 tok/s** (decode), 48.510 tok/s (prefill), TTFT 453.6 ms.
     - Text: Identical token-for-token (0 divergent tokens).
     - Delta: **-0.581 tok/s (-3.8%)**.

2. **Long Context:** `"Summarize the history of mathematics from ancient Babylon and Egypt to modern calculus and set theory in concise bullet points."` (35 prompt tokens, 64 generated tokens, temperature 0):
   - **Production Baseline (`fused2_2col` + finalize):**
     - Throughput: **15.038 tok/s** (decode), 28.104 tok/s (prefill), TTFT 1245.5 ms.
     - Text: *"Here is a concise summary of the history of mathematics: **Ancient Foundations** * **Babylon & Egypt (c. 3000–500 BCE):** Development of practical arithmetic, geometry for land surveying, and base-60 systems. Early use of right-angle calculations and"*
   - **Fused MLP Candidate (`fused2_co_gelu` via `KAPLUMBA_FUSED_MLP=1`):**
     - Throughput: **14.484 tok/s** (decode), 28.165 tok/s (prefill), TTFT 1242.8 ms.
     - Text: Identical token-for-token (0 divergent tokens).
     - Delta: **-0.554 tok/s (-3.7%)**.

3. **Swap & Memory Proof:**
   - Pre-benchmark: `1669 MiB` swap used.
   - Post-benchmark: `1668.81M` swap used (`sysctl vm.swapusage`).
   - Swap growth: **0 bytes**.

### Architectural Root-Cause Analysis (Why Fusion Regressed Decode)

Per `AGENTS.md §7` (negative result documentation):
1. **The Fused Epilogue was not a bottleneck:**
   In the GPU profile table, `gated_gelu` (`linear_finalize_gated_gelu_and_down_input_transform`) consumed only **0.272 ms** across all 60 layers (0.0045 ms/layer, or 0.4% of token step time). Eliminating this dispatch saves at most 0.27 ms.
2. **K-Reduction Parallelism Loss:**
   - In production `linear_gemv_ishizuki_k3_fused2_2col`, each threadgroup evaluates 2 tiles (32 channels), launching 672 threadgroups. All 8 SIMD groups in each threadgroup cooperate on the K loop (`step = SG * 2 = 16`), reducing K loop iterations to $336 / 16 = 21$ iterations per thread.
   - In `linear_gemv_ishizuki_k3_fused2_co_gelu`, 128 channels are grouped in one threadgroup so that SIMD group 0 can execute the 128-element Walsh transform. Consequently, each of the 8 SIMD groups computes its own tile independently, running through the entire K dimension sequentially (`step = 2`), taking **168 iterations** ($8\times$ more loop trips).
   - The threadgroup count drops from 672 to 168 (a $4\times$ drop in threadgroup concurrency on 20 GPU cores), leading to worse memory latency hiding and longer execution times that outweigh the 0.27 ms dispatch savings.
3. **Standing Decision:**
   Gated `linear_gemv_ishizuki_k3_fused2_co_gelu` behind `KAPLUMBA_FUSED_MLP=1`. The production default remains on `linear_gemv_ishizuki_k3_fused2_2col` at 15.1–15.2 tok/s.

