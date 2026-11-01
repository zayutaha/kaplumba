# T7.3o — trace-off current-candidate baseline

Date: 2026-11-02 local (capture UTC timestamps are 2026-11-01). One native model process; no profiler, token trace, decode trace, or device sampler enabled.

## Setup

- Source checkout: `/private/tmp/splash-s2-integrated`, commit `c096d3554518b9a104cc6b664f966c67af7f4c3e`.
- Binary: `/private/tmp/splash-s2-integrated-build/splash`, SHA-256 `0ab274aa55b381e6408072968db92d923d3f428482a1b479a92e8343dade602a`.
- Model: `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S`, resolved layout directory `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`. Native `/status` reported build ID `src-1ba927a379c87cacdff26eaa0d4733b341cd82e01c5015d0281b5cd5de14f0fa`, loaded layout hash `11303e9066bbeade37cf599e28766ef0cb822ae6aa954e4f23dd99ec7ed8b101`, and target-model hash `ce930ebfbbe5f71b67d227d93a79144f5b5e169b052cc44cf10f215eb024c9db`; retain both the resolved-directory ID and runtime-reported identities.
- HTTP chat endpoint, short frozen prompt (83 input tokens), greedy temperature 0 / seed 42, 128 max and 128 emitted completion tokens.
- `--expert-memory 9200M`, `--ple-memory 32M`, `--max-context 8192`, INT8 KV and FP32 state. DFlash, refit every 8, ARC isolated expert pools, overlap, staged MoE tile, bounded:1 read-ahead, one prefetch candidate, 8 ahead readers, forced load.
- No device counter. Native `/status` reported memory-pressure warning and nominal thermal state during both requests. The server emitted the selected settings at startup and shut down cleanly after the two requests. No other Splash model process was running.

## Results

| Replicate | Cached prompt tokens | Native server log rate | SSE first-to-last interval | Derived SSE rate | TTFT |
|---|---:|---:|---:|---:|---:|
| r1 | 0 | 10.5 tok/s | 12.111609 s | 10.568 tok/s | 11.479 s |
| r2 | 64 | 10.7 tok/s | 11.847678 s | 10.804 tok/s | 2.186 s |

Each run emitted 128 completion tokens. Both outputs are identical: concatenated reasoning/content text is 715 characters with SHA-256 `a628c0f7430e7466a047ec72ddb84a0f7019007e5fc9b1a4ed977eb69401cb16`. The SSE-derived rates closely agree with the native server's printed rates (within 0.11 tok/s). This supports using first-to-last generated-event timing as an approximation on this capture, while native token/cycle telemetry remains the stronger decode clock. It does not make SSE event boundaries equivalent to token or cycle timestamps.

R1 and r2 are not independent cold starts: r2 has a 64-token cached prompt. Rates are two observations under a memory warning, not an acceptance median. The trace-free rerun does not reproduce the historical 11.12 tok/s receipt; that older receipt lacks this binary identity and cannot be treated as a matched regression. Neither result explains the approximately 4.6x gap from the 50 tok/s goal.

## Interpretation

This validates that the chosen user-facing measurement is close to the server's own request rate for these two captures; it does **not** validate multiplication of a single GPU command duration by output yield. The prior complete-cycle audit remains the correct explanation: measured host-step gaps dominate the current candidate, while the zero-gap command envelope is itself just above the 50 tok/s same-yield budget. The next runtime experiment must target causal demand readiness/host gaps and preserve the complete-cycle denominator; changing the benchmark formula cannot produce 50 tok/s.

## Reproduction

The exact launch profile and capture arguments are preserved in `implementation_notes.md` and the parent handover. Receipts and raw SSE are in this directory. The full `/status` response is `/tmp/iq3-current-status.json`; it is intentionally not copied wholesale because it contains transient per-process runtime counters. Process log at shutdown reported: r1 `TTFT 11.5s · 10.5 tok/s · 2.8 tok/cycle`; r2 `TTFT 2.2s · 10.7 tok/s · 2.6 tok/cycle`.
