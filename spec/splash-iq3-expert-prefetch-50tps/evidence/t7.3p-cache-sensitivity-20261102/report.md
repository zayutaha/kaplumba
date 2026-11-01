# T7.3p — near-limit expert-cache sensitivity

Date: 2026-11-02. Serial model processes; no trace, profiler, or physical-device sampler.

## Identity and settings

Both arms used source commit `c096d3554518b9a104cc6b664f966c67af7f4c3e`, native binary SHA-256 `0ab274aa55b381e6408072968db92d923d3f428482a1b479a92e8343dade602a`, the same IQ3_S model, frozen 83-token prompt, greedy seed 42, and 128 generated tokens. All used DFlash/refit-8, ARC isolated pools, overlap, staged MoE tile, bounded:1 read-ahead, one prefetch candidate, INT8 KV, FP32 state and 32 MiB PLE.

The **A arm** used `--expert-memory 9200M`, `--max-context 8185`, `--max-cache-disk 0`; startup allocated 4,128 expert slots / 8,268 MiB. Its two requests had 0 and 64 cached prompt tokens. The **B arm** used `--expert-memory 9500M`, `--max-context 8185`; startup allocated 4,320 slots / 8,652 MiB (+192 slots, +384 MiB). Native startup explicitly said there was no room for 113 MiB of state staging, so state staging was disabled. All three B requests had zero cached prompt tokens. Both arms reported memory-pressure warning; the 9,500 MiB server also logged `Memory: growth paused`. The processes ran B, then A, then B; each exited before the next started.

This is the closest safe cache-capacity screen, not a perfectly isolated cache-only A/B: the higher cache setting displaces state staging under the same hard memory plan, and prompt-prefix reuse consequently differs. This measures the actual memory tradeoff at the setting, but cannot attribute a small decode-rate difference to slot capacity alone.

## Throughput results

Rates below use exactly 128 completion tokens divided by the capture's first-to-last nonempty SSE output interval. Native server log rates, where preserved, agree within rounding.

| Arm / request | Cached prompt tokens | Decode interval | SSE-derived tok/s | TTFT |
|---|---:|---:|---:|---:|
| A 9,200M r1 | 0 | 11.814031 s | 10.835 | 11.435 s |
| A 9,200M r2 | 64 | 11.560199 s | 11.073 | 2.190 s |
| B 9,500M r1 | 0 | 11.906612 s | 10.750 | 10.840 s |
| B 9,500M r2 | 0 | 11.193925 s | 11.435 | 11.312 s |
| B 9,500M r3 | 0 | 11.768759 s | 10.876 | 11.292 s |

A median: **10.953 tok/s** (10.835–11.073). B median: **10.876 tok/s** (10.750–11.435), 0.7% below A. Server logs print A rates 10.7 and 11.0 tok/s, and B r3 at 10.8 tok/s. The B r2 high value is not reproduced by r3; observed spread is larger than the median difference. All five output texts are identical at 715 characters, SHA-256 `a628c0f7430e7466a047ec72ddb84a0f7019007e5fc9b1a4ed977eb69401cb16`.

## Decision

An extra 384 MiB / 192 expert slots did not produce a measurable decode gain in this small screen. It also removed the 113 MiB state-staging allocation and prompt-prefix reuse: B TTFT stayed near 11 seconds, while the cached A request reached first output in 2.19 seconds. Keep the 9,200 MiB configuration; do not spend more time on a uniform cache increase. This does not establish a 50 tok/s ceiling or satisfy acceptance: both arms are around 11 tok/s, the memory warning was present, there are only two A and three B runs, and the workload is only 128 outputs.

The 10,500 MiB launch separately failed before Ready by 952,868,632 B under the same binary/settings (T7.3n). Reaching the 128-slot/pool cache-oracle geometry would require a 12.904 GB expert arena, far beyond the measured 9,500 MiB/8,652 MiB allocation. The next path is to reduce actual source demand or prove a causal schedule that hides it under measured deadlines; simply increasing resident slots is not supported by these tests.

Raw receipts, SSE, and process logs are in this directory. The A server log records 10.7/11.0 tok/s; the B log records 10.8 tok/s for r3. Capture r1/r2 server rates were emitted in the live run log; use their saved receipts for exact wall intervals.
