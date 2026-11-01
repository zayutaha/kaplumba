# Live candidate screen and timing reconciliation

Date: 2026-11-01. One native server process at a time; started directly through the existing server launcher, then stopped before finishing. No source changes were made for this screen.

## Arm

- Source checkout: `/private/tmp/splash-s2-integrated`, commit `48c38bc421524e32cad5ca6fb5a6d71bcc011005`.
- Binary SHA-256: `0ab274aa55b381e6408072968db92d923d3f428482a1b479a92e8343dade602a`.
- Metallib SHA-256: `394aab6e0ed99a9362b2a7e7a48d02a272dd570c48c0dea934b3248820e834d1`.
- Model: verified resolved IQ3_S layout `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`; INT8 KV, FP32 state, 9200M expert memory, 8192 context.
- Server environment: `SPLASH_VERIFY_PRIOR=dflash`, `SPLASH_VERIFY_REFIT_CYCLES=8`, `SPLASH_VERIFY_ROWS=auto`, `SPLASH_DECODE_MODE=dflash`, `SPLASH_EXPERT_EXECUTION=overlap`, `SPLASH_EXPERT_CACHE_POLICY=arc`, `SPLASH_EXPERT_READ_AHEAD=bounded:1`, `SPLASH_EXPERT_PREFETCH_LIMIT=1`, `SPLASH_FORCE_LOAD=1`, `SPLASH_EXPERT_ISOLATE_BLOCKS=1`, `SPLASH_AHEAD_READERS=8`, `SPLASH_WEIGHT_NOCACHE=0`, `SPLASH_MOE_TILE=staged`.
- Requests: identical 83-token short prompt; greedy, seed 42, 128 generated output tokens, streaming, storage sampler disabled. Raw bodies and exact receipts are adjacent.

## Results

| Replicate | Prompt-cache tokens | TTFT | First-to-last output events | Rate (128 / interval) |
|---|---:|---:|---:|---:|
| live-a | 0 | 25.155 s | 15.922 s | 8.04 tok/s |
| live-b | 64 | 2.244 s | 13.165 s | 9.72 tok/s |

The event-window formula is the same as Stage 13's receipt: Stage 13 recorded 128 tokens, 64 cached prompt tokens, 11.512732 s first-to-last, or 11.12 tok/s. This screen does not reproduce that rate. It is not a clean A/B: Stage 13's binary hash is absent, the screen used the later `48c38bc` build, and the two live repetitions have different prompt-cache state. Status showed `memory_pressure=warning`, host headroom `220,133,608` bytes and actual peak `16,944,136,192` bytes; the screen is a diagnostic, not acceptance evidence.

## What the status counters do and do not say

After both requests, `/status` reported 94 decode stages, `decode.total_wall_ms=31,285.85355`, and `decode.last_gpu_ms=70.63`. The last value describes the final command span, not the request's average shader-only time. The 31.286 s aggregate is an inclusive command/wall span and should not be divided into a shader-only attribution. Therefore the handover's `2.8 tokens / 56.4 ms = 49.6 tok/s pure GPU` does not establish a 50 tok/s reachable floor: it uses a last-cycle span and labels an inclusive boundary as shader time.

ExpertStore counters accumulated over both requests: 76.802 GB logical source bytes (`67.826 GB` demand, `8.976 GB` prefetch), of which `4.747 GB` prefetch was counted useful and `4.229 GB` unused; group hit rate `76.03%`. These are loader/source accounting, not measured physical SSD bytes or exposed wall stalls. Host-step totals (`23,735 ms` work, `1,634 ms` resume) overlap other execution and are not additive request-wall attribution. No physical-disk counter or swap delta was recorded in this diagnostic.

## Conclusion / next experiment

The Stage 13 receipt and this screen use the same throughput endpoint, so the disagreement is not explained by that endpoint. The live result is slower and is confounded by build identity, memory pressure, and cache state. No claim that the 50 tok/s target is achievable or impossible follows. Next, freeze binary/metallib hashes and host state, then run paired warm-cache repeats under one server for the current candidate and one changed control, preserving first/last output timestamps, native per-request status deltas, OS footprint and swap. Separately, T3g/T3f must measure average command boundaries and true same-state resident-cycle feasibility before treating any remainder as GPU compute.

Physical SSD counter follow-up was attempted with the documented candidate profile, but the native server did not reach readiness after load/warmup while `top` showed only 136 MiB unused. It was stopped before sending a request. No device-counter sample was taken; this does not support or reject the handover's SSD-saturation claim.
