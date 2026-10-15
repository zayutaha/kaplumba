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
