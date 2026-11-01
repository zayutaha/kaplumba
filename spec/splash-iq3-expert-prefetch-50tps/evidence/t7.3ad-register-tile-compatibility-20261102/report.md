# T7.3ad — staged versus existing register tile on IQ3_S

Date: 2026-11-02 local. Tested existing `SPLASH_MOE_TILE=staged|register` modes with the same d760147 binary and 9,200 MiB serving profile. Throughput uses native `/status` output-token deltas divided by decode wall time, with TTFT excluded.

## Staged control

- Model: Qwen3.8 Flash Next IQ3_S; frozen 83-token prompt; greedy seed 42; 128-token cap.
- DFlash/refit8, auto rows, INT8 KV/FP32 state, ARC/isolated/overlap, bounded:1/prefetch1, 8 ahead readers, `F_NOCACHE=1`.
- One staged run emitted 128 IDs in 11,297.625 ms native decode wall = **11.330 tok/s** (TTFT 11.060 s; zero cached prompt tokens). Output hash is in `/tmp/tile-staged-a1.receipt.json` and raw response in `/tmp/tile-staged-a1.raw.json`.

## Register outcome

The matching register-mode server did not reach Ready or process a request. Startup's maximum-prefill bootstrap rejected the model with:

```text
the register expert tile does not take q20 weights of 640 inputs
```

The refusal occurred before any throughput sample. It is an unsupported-shape result, not a register-tile performance regression. The process shut down; system swap remained at 2,927.19 MB.

## Decision

Keep staged for this IQ3_S layout. The existing register path cannot be compared until it supports the model's q20/640-input expert shape. No kernel code changed. A separate register-kernel implementation would need its own exactness and A/B tasks, and would target only the remaining compute portion; it does not address the measured dominant source-read wait. Full register startup output is not retained; the diagnostic refusal is recorded in this report and the conversation log.
