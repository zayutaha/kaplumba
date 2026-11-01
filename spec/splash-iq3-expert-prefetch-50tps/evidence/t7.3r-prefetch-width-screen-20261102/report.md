# T7.3r — Bounded read-ahead width screen with native decode clock

Date: 2026-11-02. Same production source `c096d3554518b9a104cc6b664f966c67af7f4c3e`, binary SHA-256 `0ab274aa55b381e6408072968db92d923d3f428482a1b479a92e8343dade602a`, IQ3_S layout, 9,200 MiB expert cache, DFlash/refit-8, ARC isolated pools, overlap/staged, 83-token prompt, greedy seed 42, no trace or device sampler. Only change: `SPLASH_EXPERT_READ_AHEAD=bounded:1` + `SPLASH_EXPERT_PREFETCH_LIMIT=1` (A) versus `bounded:2` + limit 2 (B). Each measured request followed one same-prompt one-token prime and had 64 cached prompt tokens. Native decode status was bracketed around each 128-token measured request; TTFT excluded.

| Order | Arm | Native IDs | Decode wall | tok/s | Memory pressure |
|---|---|---:|---:|---:|---|
| 1 | A bounded:1 | 128 | 11,915.439 ms | 10.742 | warning |
| 2 | B bounded:2 | 128 | 11,894.593 ms | 10.761 | warning |
| 3 | B bounded:2 repeat, same process | 128 | 11,667.243 ms | 10.971 | warning |

B median is 10.866 tok/s; its two-run spread is 0.210 tok/s. The single A result is inside that spread and has no within-arm variance estimate. This is inconclusive; it does not justify widening from one to two candidates. A second A arm and strict ABAB sequence were not run after system swap rose during the session. Whole-session swap moved from 2,636.50 to 2,789.94 MiB; this is system-wide and cannot be attributed to one arm. The performance runs are diagnostics under memory-pressure warning, not acceptance.

The initial A prime was accidentally requested with native throughput validation. It emitted one token directly from prefill; `/status` had zero decode IDs/wall and the client correctly rejected the token-usage mismatch. The prime is setup only and is not included in the results. This confirms one-token prefill output has no valid decode-rate denominator; use a multi-token measured request.

## Reproduction

Use the same documented server command/profile, switching only `SPLASH_EXPERT_READ_AHEAD` and `SPLASH_EXPERT_PREFETCH_LIMIT`. For each server, prime once with `max_tokens=1` without `--native-status`; then measure `max_tokens=128` with `--native-status`. The adjacent receipts embed the native before/after snapshots and raw SSE. No model process remains active.
