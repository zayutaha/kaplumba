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
