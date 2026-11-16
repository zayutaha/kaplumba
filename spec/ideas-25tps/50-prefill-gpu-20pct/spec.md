# spec/ideas-25tps/50 — prefill GPU time −20%, bit-exact (feeds spec 49's 465 tok/s)

## Goal

Cut the GPU time of a long-paste prefill in the Splash engine by ≥ 20% (12.1 s → ≤ 9.5 s
attributed GPU time for the 4,792-token paste of spec 49), with **bit-identical outputs**, so
that once spec 49 overlaps SSD reads with compute (SSD ≈ 42.4 GB / 5.5–6.9 GB/s ≈ 6–8 s), the paste
prefills at ≥ 465 tok/s (≤ 10.3 s wall for 4,792 tokens). Metric: **pp/s** (GPU ms per prefill).

## Baseline (evidence/optimes-t3-em2048x3.txt; spec 49 T2 build ec06375, expert-major, one 4.7k-row
command, `SPLASH_GPU_OP_TIMES`)

```text
attributed 12,149 ms
gguf_prefill_q80_a            1982   (ssm_out 6144→2560 ×36, attn_output ×12, shexp down 640→2560 ×48 ≈ 834M params → ~4.0 TFLOPS)
moe_expert_gguf_m32_gate_up_mixed 1970 + _gate_up 991 + _m32_a (down) 1443 = 4404  (~22.5 TFLOP → ~5.1 TFLOPS)
gguf_prefill_q6k_a            1332   (~1.02B params → ~7.4 TFLOPS)
gguf_prefill_q5k_a 572, iq4xs 357, q4k 321  (~7.4–8.7 TFLOPS)
prefill_attention_q8_sparse   551,  block_indexer_score 301, prefill_gdn_scan 408
moe_expert_load               532   (GPU repack of streamed experts staging → slot planes, gguf_repack.metal:203)
gguf_float_bf16_f32 190, gguf_repack 178, hyper_connection_* ~375, moe_gather_rows 82, moe_combine 80
```
Param counts from bench/ggufls.py over the GGUF (shard 1 holds all non-expert tensors).
Active compute ≈ 11.5 GFLOP/token → 4,792 tokens ≈ 55 TFLOP; GPU practical peak unknown (T0 measures).

## Non-goals / restrictions (user directives, none relaxable)

- **Bit-identical outputs** for every changed kernel vs the current kernel on real shapes and real
  weights (compare output buffers bitwise; `dev/tools/kernel_identity.py` exists). Re-tiling rows/columns
  is allowed only if each output element's K-accumulation order and precision are unchanged.
- No quantization / precision change of weights, activations, KV, state. No ANE W8A8 split (it requantizes
  to int8 — forbidden). No expert skipping or approximate routing.
- No memory increase (idle or peak footprint). No disk layout that needs a second copy of experts.bin
  (disk has 21 GB free; plane layout is +18% bytes and would slow SSD-bound decode — killed 2026-11-16).
- No decode tg/s regression (decode uses some of the same kernels: any shared-kernel change must be
  measured on decode too, or be prefill-only).
- No new/external hardware, no cloud.
- GPU discipline: another agent (spec 49) runs model benchmarks. Run GPU **timing** microbenchmarks only
  when `pgrep -f '[s]plash serve-native'` is empty; correctness checks may run anytime but keep each
  GPU burst short (< 30 s). Never load the model yourself unless no serve-native is running and spec 49's
  agent is not mid-ABAB (check its evidence dir mtimes); prefer synthetic/real-weight microbenchmarks.

## Requirements

- R1 Measure practical GPU peak on this M4 Pro (simdgroup-matrix fp16/bf16 FMA microkernel) and each top
  kernel's efficiency at the real prefill shapes (rows = 4,792 or 2,048; real K/N; expert row counts from
  routing ~94 rows/expert avg). Rank by recoverable ms.
- R2 Optimize the top kernels by recoverable ms (expected order: q80 prefill, MoE expert gate_up/down
  at prefill row counts, moe_expert_load bandwidth, hyper_connection/conversion fusion), each bit-identical,
  each separately committed with before/after microbenchmark (median of ≥5, spread).
- R3 End-to-end: on the spec 49 build + these kernels, attributed GPU ms for the 4,792-token paste ≤ 9.5 s
  (`SPLASH_GPU_OP_TIMES`), greedy identity PASS vs spec 49 base on its ident.py prompts.
- R4 No decode regression: decode microbenchmark / tg/s unchanged within spread for any shared kernel.

## Acceptance criteria

- A1 ≥ 20% less attributed GPU time on the paste (≤ 9.5 s), 3 runs.
- A2 Every changed kernel bitwise identical on real shapes (with a sabotage run proving the check fails).
- A3 Footprint not above base; decode tg/s within spread.
- If R1 shows ≤ 9.5 s is unreachable bit-exactly, report the measured floor per kernel and stop.

## Open questions

- Q1 Practical fp16 simdgroup-matrix peak on M4 Pro 20-core (T0).
- Q2 Whether q80's lower efficiency is shape-driven (shexp down K=640) or kernel-driven.
