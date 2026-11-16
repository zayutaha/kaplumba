# spec/ideas-25tps/52 — prefill GPU time toward its floor (user target: 800 tok/s long pastes)

## Goal

Cut the GPU time of a long-paste prefill in the Splash engine as far as physics allows. User target
(2026-11-16): **800 tok/s** on long pastes (4,792 tokens ≤ 6.0 s), intermediate target 465 tok/s.
Metric: pp/s; GPU attributed ms per paste (`SPLASH_GPU_OP_TIMES`) and paste TTFT.

## Baseline (engine branch agent/prefill @ 1d92fa3, expert-major env; spec 49/50 notes)

```text
4,792-token paste TTFT 17.2 s (with slot lending, memory-neutral) ≈ 280 tok/s
GPU attributed ≈ 12.7 s: dense matmuls ~4.9 s (90-94% of 7.7 TFLOPS practical peak),
MoE expert matmuls ~4.4 s (~66% of peak in situ), moe_gather_rows 0.53 s (2,256 tiny dependent
dispatches ~0.2 ms idle each), moe_expert_load ~0.36 s (after e157ed3), attention 0.55, GDN scan 0.41,
block_indexer_score 0.30, hyper_connection_* ~0.38, bf16->f32 conversions 0.19, gguf_repack 0.18, ...
Non-GPU wall: SSD stage waits ~3 s, slot lend/restore ~0.5 s.
Floor: ~57 TFLOP of matmul per paste → 7.4 s at 7.7 TFLOPS on the GPU alone.
```
spec 51 (coordinator, in progress, NOT this spec's files) adds the CPU SME units (3.25 TFLOPS sustained
concurrently with the GPU, measured) for a column slice of dense projections. 800 tok/s needs GPU work
other than dense matmuls to shrink drastically too.

## Restrictions (user directives — none relaxable)

- No quality loss: greedy token identity on spec 49 `bench/ident.py` prompts (short, chat4, mid, 48-token
  paste5k summary) vs the base engine; report top-logit gap. **Rounding-level differences from changed
  accumulation order are allowed** (same category as spec 49's command-size difference), **precision
  reductions are not**: weights stay as stored, activations bf16, accumulation fp32, no fp16 accumulate,
  no int8/W8A8, no ANE requantization, no expert skipping/pruning, no top-k change, no approximate routing.
- No memory increase: peak and idle phys_footprint ≤ base (15.26 GB peak; spec 49 lending keeps 15.16).
- No decode tg/s regression (decode kernels may be shared — measure, or keep changes prefill-only).
- No new/external hardware, no cloud.
- One model process at a time; run directly, never lockf/gpuq; engine lock exit 75 = busy, retry later.
  Run benchmarks under `caffeinate -ims`.

## Requirements

- R1 Per-op in-situ profile of the paste on the current branch with per-dispatch rows/shape; rank by
  recoverable ms against each op's own floor (FLOPs at 7.7 TFLOPS or bytes at ~220 GB/s).
- R2 MoE expert kernels at prefill row counts (avg ~94 rows/expert per 4.7k command, ~40 per 2048-row chunk;
  gate/up IQ3_XXS 2560→640, down IQ4_NL 640→2560): raise from ~66% toward ~90% of peak. Ideas: tile shapes
  freed by allowing rounding-level order changes, gate+up fused single pass, fewer partial tiles (sort/
  pack rows per expert), dequant once per expert across all its rows (whole-command expert-major), larger
  per-threadgroup work, better occupancy.
- R3 Kill dispatch-serialisation overheads: moe_gather_rows (2,256 dependent tiny dispatches), per-subset
  load/combine, hyper-connection chains, conversions — fuse or batch (indirect grids, one dispatch per
  layer-chunk), keeping memory flat.
- R4 Attention / GDN scan / block indexer at long prefill: check each against its floor; optimize the
  ones with ≥ 0.1 s recoverable.
- R5 Dead compute: layer 47 post-mixer work for all prompt rows but the last (drafter reads target layers
  5,15,25,35,45 only; spec 50 T7 proposal).
- R6 End to end: paste 4.8k and 8k TTFT and pp/s, ABAB ≥ 3, identity PASS (with a sabotage run proving the
  identity check fails on a broken kernel), footprint ≤ base, decode tg/s unchanged within spread.

## Acceptance criteria

- A1 Measured paste pp/s improvement over 1d92fa3 with every change identity-gated; report per-change ms.
- A2 Report the remaining GPU floor per op honestly; 800 tok/s is the direction, not a fake claim.

## Open questions

- Q1 How far MoE kernels can go at ~40-94 rows/expert on M4 Pro.
