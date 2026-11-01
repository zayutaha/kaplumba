# T7.3g — cache headroom screen and native remeasurement

Date: 2026-11-02. Model: IQ3_S resolved layout `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`. Splash source: `/private/tmp/splash-s2-integrated`, commit `c096d3554518b9a104cc6b664f966c67af7f4c3e`. Binary SHA-256 `0ab274aa55b381e6408072968db92d923d3f428482a1b479a92e8343dade602a`; metallib SHA-256 `394aab6e0ed99a9362b2a7e7a48d02a272dd570c48c0dea934b3248820e834d1`.

## Measurement correction

The old “2.8 outputs / 56.4 ms = 49.6 tok/s GPU” is not a valid estimate of request throughput. `last_gpu_ms` is one most-recent command span; it is neither a complete decode cycle nor shader-only execution. The authoritative measurement is the sum of complete native decode-cycle wall intervals, reconciled against native emitted token IDs. A fresh 9,200 MiB trace-on request produced:

| Measurement | Result |
|---|---:|
| Native output IDs / complete cycles | 128 / 54 |
| Sum of complete cycle command wall | 11,615.934 ms |
| Decode rate by ratio of sums | **11.019 tok/s** |
| Native token-batch rate (first batch excluded) | 10.893 tok/s |
| Cycle output IDs exactly equal native token IDs | yes |
| Sum of GPU command spans | 11,601.503 ms |
| GPU-command-buffer envelope excluding measured host-step gaps | 2,628.003 ms |
| Host-step gap span inside GPU-command envelope | 8,973.500 ms (77.35%) |
| Zero-host-gap cycle-wall residual / implied rate | 2,642.434 ms / **48.440 tok/s** |
| Mean observed complete cycle | 215.110 ms |
| Same-yield cycle budget for 50 tok/s | 47.407 ms |
| Raw GPU acceptance selections (cycle-trace `accepted`) | 98 |
| Status-credited retained accepted draft tokens | 73 |

The analyzer is intentionally not given fake zero-byte logical-I/O snapshots. A small Ruby reconciliation command selected public request ID `2` from the bounded traces, compared the flattened token IDs with cycle outputs, and summed `command_wall_ns`, `gpu_command_span_ns`, and `host_wait_ns`. Both trace end records report zero dropped events and `truncated=false`. `/status` independently reports 128 decode outputs, 11,615.934 ms decode wall and 11,658.660 ms cycle wall; its 11.019 tok/s rate agrees with the native trace. The trace-on run is diagnostic; use the trace-off A/B/A results for throughput comparison.

The raw cycle-trace `accepted` field sums to 98 GPU acceptance selections. This is not the number of draft tokens committed to output: `/status` reports 73 `accepted_draft_tokens` from 104 drafted tokens (70.19%). In `Runtime.cpp`, the trace records `laneResult.accepted` before applying the retained-row cap and terminal-draft subtraction; the status path applies both. Use the status counter for committed acceptance and label the trace field raw.

The runtime source defines `gpuSeconds` as first command-buffer GPU start through last GPU end. Its host wait is the sum of gaps `after.GPUStartTime - before.GPUEndTime` around host steps. Therefore subtracting the host gaps yields 2,628.003 ms of command-buffer GPU-time envelope; the parallel zero-gap request-wall residual is 2,642.434 ms, or 48.440 tokens/s. This is a useful no-host-gap ceiling for the exact trace, not an observed throughput and not shader-only attribution; other GPU scheduling delays may remain inside command-buffer intervals. The gap is host-step wait, not automatically physical SSD service.

## 9,200 MiB A / 10,500 MiB B / 9,200 MiB A cache screen

All successful requests used the same frozen 83-token prompt, greedy seed 42 and 128 output tokens. Trace and storage-counter instrumentation were off for the three A arms. They ran at 9,200 MiB ARC isolated-block cache, INT8 KV, FP32 recurrent state, DFlash/refit-8, auto verification rows, overlap execution and bounded-one read-ahead. Each request had 64 cached prompt tokens. A1, A2 and A3 generated identical response text (SHA-256 `a628c0f7430e7466a047ec72ddb84a0f7019007e5fc9b1a4ed977eb69401cb16` after assembling SSE content); the separately traced repeat reconciles exact token IDs and cycles.

| Arm | Native status rate | Decode wall for 128 outputs | Pressure | Outcome |
|---|---:|---:|---|---|
| A1, 9,200 MiB | 10.9833 tok/s | 11.6541 s | warning | completed |
| A2, 9,200 MiB | 10.9250 tok/s | 11.7163 s | warning | completed |
| B, 10,500 MiB | n/a | n/a | hard memory refusal | no request ran |
| A3, 9,200 MiB | 11.0709 tok/s | 11.5619 s | warning | completed |

The three-control median is 10.9833 tok/s, range 10.9250–11.0709 (1.33% max/min). The B server loaded weights but failed before Ready/request, so it has no throughput result and cannot be treated as a slower B arm. A direct recapture on 2026-11-02 confirmed the hard budget was `17,995,923,456` bytes, fixed runtime `18,563,768,088` bytes, minimum dynamic runtime `385,024,000` bytes, minimum required `18,948,792,088` bytes, and deficit `952,868,632` bytes. The deficit is minimum-required minus hard-budget; fixed-runtime to minimum-required differs by exactly the minimum dynamic runtime. See `evidence/t7.3n-refusal-recapture-20261102/report.md` and its full launch log. This confirms the specific 10,500 MiB startup refusal; it does not establish which other cache geometries fit. All A measurements were taken under `memory_pressure=warning`; they are diagnostic, not resource acceptance. The 9,200 MiB status footprint fields are engine allocation accounting, not OS `phys_footprint`.

The fresh trace capture was another 9,200 MiB run. Before launch, `top` reported 14 GiB unused and swap used 2,779.62 MiB. After shutdown, `top` reported 15 GiB unused and swap used 2,763.62 MiB. The process guard remained enabled. The status still reported warning pressure while the model was loaded.

## Decision

The measured end-to-end rate is 11.019 tok/s; the zero-host-gap residual is 48.440 tok/s. This distinction explains why the earlier ~50 tok/s compute-side estimate looked plausible while user-visible decode remained near 11 tok/s. The single `last_gpu_ms` division is not a request rate, but it was pointing toward a near-50 compute-side ceiling. The remaining work is to reduce the measured host-step gaps and slightly lower active-cycle work. The 10.5 GiB cache experiment is blocked by the runtime hard budget, so cache growth cannot supply the missing speed under this configuration.

At the measured yield of 128 outputs over 54 cycles, the target allows 47.407 ms per cycle. Current mean complete-cycle wall is 215.1 ms; removing all measured host-step gaps leaves 48.934 ms/cycle (48.440 tok/s). Thus eliminating those gaps alone is close but insufficient, and is only a counterfactual. The next experiment should reduce these gaps and demanded expert bytes within the existing memory ceiling, then verify exact output IDs and complete-cycle wall in a trace-off A/B with a separate trace-on diagnostic. Do not use the host-wait counter alone as physical-SSD attribution.

## Artifacts

- `t73g-a1..a3.json`, `.raw`, and status snapshots: 9,200 MiB controls and exact response artifacts.
- `t73g-remeasure.json`, `.raw`, `-before-request.json`, `-after-request.json`: trace-on repeat and request status delta.
- `t73g-remeasure-token.jsonl`, `t73g-remeasure-cycle.jsonl`: full bounded traces (server warmup, prime and measured request; public request 2 was reconciled).
- `t73g-remeasure-server.log`: startup, Ready and shutdown transcript.
- 10,500 MiB refusal values are transcribed from the direct launch output; that process refused before Ready and before any benchmark request. No throughput receipt exists for B.
