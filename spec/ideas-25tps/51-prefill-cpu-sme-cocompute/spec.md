# spec/ideas-25tps/51 — prefill CPU (SME/AMX) co-compute of dense projections

## Goal

Add the CPU's matrix units as a second compute engine for long-paste prefill: the CPU computes a column
slice of the dense prefill projections (fp32, via Accelerate BLAS on the M4 Pro SME units) concurrently
with the GPU computing the rest, so the paste's compute time drops from ~12.2 s (GPU alone, spec 50 T6
after T8/T2 fixes) to ≤ ~9.5 s and, with spec 49's SSD overlap, the 4,792-token paste prefills at
**≥ 465 tok/s (≤ 10.3 s wall)**. Metric: pp/s.

## Evidence (evidence/concurrency-2026-11-16.txt, bench/cpugemm.c, bench/concur.sh)

```text
GPU sg_fma alone 7.71 TFLOPS | CPU cblas_sgemm 2048x2560x6144 alone 3.17 TFLOPS (20.3 ms)
both concurrently: GPU 7.70 | CPU 3.20   → no mutual slowdown (short run; sustained run is T0)
cblas_sgemm 2048x10240x2560: 2.93 TFLOPS
```
Balance on paper: dense matmul ≈ 34.7 TFLOP for the paste (7.24 GFLOP/token, spec 50 notes). With GPU at
7.1 TFLOPS and CPU at ~2.5 effective, moving X TFLOP to the CPU equalises at X ≈ 22 TFLOP → ~9 s each.

## Non-goals / restrictions (user directives — none relaxable)

- No quantization / precision reduction. CPU computes in **fp32** (weights dequantized exactly from their
  GGUF formats to fp32, activations converted from the same bf16 the GPU reads). Results are rounding-level
  different from the GPU path (accumulation order/hardware), like spec 49's command-size difference;
  gate = greedy token identity on spec 49's ident.py prompts (incl. the 48-token paste5k summary) + logit
  gap reported. No int8/fp16-accumulate shortcuts; no ANE.
- **No memory increase** (peak or idle phys_footprint). CPU-side fp32 weight slices are transient per layer
  and must fit inside memory already budgeted (borrow from the expert arena during a long paste like spec 49
  T5, or from idle prefill scratch). No persistent fp32 weight copy.
- No decode change (prefill only; decode path untouched). No tg/s regression.
- No new/external hardware, no cloud.
- Only for commands with enough rows (≥ ~512) that the CPU share pays off; short commands stay GPU-only.

## Requirements

- R1 T0 measurements: sustained (≥ 30 s) CPU+GPU concurrent throughput (thermal/power); cblas_sgemm at the
  real slice shapes (M = 2048/603 rows; K = 2560/6144/640/320; N = slices of 10240/6144/12288/2560); BNNS/
  bf16 alternatives if any reach higher than fp32 sgemm while staying ≥ fp32-accumulate; CPU dequant speed
  per format (q8_0, q6_K, q5_K, q4_K, iq4_xs, bf16) to fp32 on E-cores/P-cores; GPU↔CPU sync latency via
  MTLSharedEvent (signal/wait round trip).
- R2 CPU linear module (new files, e.g. runtime/ops/CpuLinear.{hpp,cpp}): exact dequant to fp32 for every
  dense format present; column-slice GEMM; reads bf16 input rows from the shared Metal buffer, writes bf16
  (or the GPU kernel's output dtype/epilogue: plain, residual add, up-with-gate) into the same output buffer
  columns the GPU would have written; a worker that waits on a shared event value, computes, signals.
  Unit test vs a straightforward fp64 reference and vs the GPU kernel output (max abs/rel error reported).
- R3 Integration into the prefill graph (spec 49's files, after its T3/T5): per projection, split columns
  GPU/CPU by a measured ratio; GPU kernels dispatch over their column range only; consumers wait on the CPU
  event. Env gate `SPLASH_PREFILL_CPU_SHARE=<fraction>` (0 = off, default off until acceptance).
- R4 End to end: paste 5k/8k pp/s, identity, footprint, tg/s after paste, ABAB ≥ 3.

## Acceptance criteria

- A1 4,792-token paste ≥ 465 tok/s median of 3 (with spec 49 overlap).
- A2 Greedy identity PASS (token-level) on spec 49 ident.py prompts; logit gap reported; sabotage (wrong
  column offset) fails it.
- A3 Peak/idle footprint ≤ base; decode tg/s unchanged within spread.

## Open questions

- Q1 Sustained concurrent throughput (power limit) over a 10 s paste.
- Q2 Which projections to split (largest-N first: GDN qkv 10240, attn_q 12288, gate 6144, hc).
