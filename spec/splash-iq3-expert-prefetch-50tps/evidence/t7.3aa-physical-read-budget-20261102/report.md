# T7.3aa — physical-device read budget at the current best profile

Date: 2026-11-02 local. One native 128-output greedy request used the current best measured profile (dflash prior, `F_NOCACHE=1`) and bracketed `/status` plus the whole-device `disk0` read counter. A separate 16-sample no-model idle window bounds unrelated background reads.

## Setup and identities

- Splash source `d760147da3b13ded672b3a1bf82b166e837b51a0`; binary SHA-256 `b590d64b6bd147f6fd1a7069c3db45d6d26a292d361cedddec3ee9fab1f0bad5`.
- IQ3_S Qwen3.8 Flash Next, 9,200M expert cache, INT8 KV / FP32 state, DFlash/refit8, auto rows, ARC/block-isolated overlap, staged MoE tile, bounded:1/prefetch1, 8 ahead readers, `SPLASH_WEIGHT_NOCACHE=1`, forced load.
- 83-token prompt, greedy, seed 42, 128 output cap, zero cached prompt tokens. No profiler or route/decode trace.
- Physical counter is IOKit `disk0` (APPLE SSD AP0512Z), system-wide and not attributed to the model process. Three synchronous reads took 75.427 ms total in the capture thread. The first-output read lagged its SSE event by 24.723 ms; use native `/status` for the request rate and treat the event-clock rate as sampler-perturbed.

## Measurements

- Completion: 128 output tokens; native decode wall 11.351936 s = 11.276 tok/s. Receipt SSE rate is 11.242 tok/s, slightly lower with the synchronous first-output counter read.
- Whole-device reads from request start to completion snapshot: 52.171 GB. The prefill window through the first-output snapshot recorded 21.478 GB.
- The decode window from first-output snapshot to completion snapshot recorded 30.693 GB in 11.383215 s: 2.696 GB/s system-wide, or 239.788 MB/output.
- No-model idle control: 69.915 MB across 15.828188 s = 4.42 MB/s. Extrapolated to the decode window this is about 50 MB, under 0.2% of the observed 30.693 GB. It does not bound extra system I/O that occurs only under model memory pressure.
- Swap was 2,927.19M before and after the model run; the server was cleanly stopped before the idle control.

At the separately measured 3.35 GB/s direct-read rate, 50 tok/s allows 67 MB/output (8.576 GB over 128 outputs). The observed system-wide decode window is 3.58 times that budget; if its reads were entirely model traffic, at least 72.1% must be avoided to sustain 50 on that storage rate. The whole-device counter may include model-triggered swap/background traffic, so 72.1% is a system I/O budget comparison, not per-process source attribution. It nevertheless identifies byte reduction or additional resident reuse as the next requirement; more reader threads alone do not close it.

Raw response, full receipt and idle counter JSONL are stored beside this report.
