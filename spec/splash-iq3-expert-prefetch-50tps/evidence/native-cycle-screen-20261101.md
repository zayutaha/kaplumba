# Native token and cycle measurement screen

Date: 2026-11-01. Model: IQ3_S resolved layout `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`. Splash source: `/private/tmp/splash-s2-integrated`, commit `c096d35`. Binary: `/private/tmp/splash-s2-integrated-build/splash`, SHA-256 `0ab274aa55b381e6408072968db92d923d3f428482a1b479a92e8343dade602a`. One model process at a time; server was stopped after captures.

## Why this check was run

The earlier receipts computed `completion_tokens / first_to_last_generated_SSE_event_interval`. This uses the correct token count from the usage chunk, but event-arrival endpoints are not exact token-publication timestamps and count the first emitted batch in the numerator even though its generation preceded the timed interval. Native `SPLASH_TOKEN_TRACE` records emitted token IDs with native monotonic batch timestamps; `SPLASH_DECODE_TRACE` records the exact output IDs and inclusive cycle wall, GPU-command-span, and contained host-wait durations. The traces below reconcile on the same request.

## 5.5 GiB expert-cache captures

Both requests used `workload-1-short.txt` (83 prompt tokens), greedy seed 42, max 128 output tokens, INT8 KV, FP32 state, DFlash/all-row verification, ARC, overlap execution, staged MoE tile, bounded one-group prefetch and 5,500 MiB expert memory. The first request was uncached; the repeat had 64 cached prompt tokens. Storage counter sampling was disabled. Full HTTP receipts and raw SSE are adjacent.

| Capture | Cached prompt tokens | Native completion IDs | Native token-batch rate* | SSE `128 / first-to-last` |
|---|---:|---:|---:|---:|
| cold | 0 | 128 | 2.844 tok/s | 2.867 tok/s |
| repeated | 64 | 128 | 3.408 tok/s | 3.431 tok/s |

\*Native token-batch rate counts IDs after the first timestamped batch over first-to-last native batch time, matching `iq3_baseline_analysis.rb`. The first batch had one token in both captures. The SSE shortcut was about 0.8% high in these runs; event chunking itself did not cause a multi-fold error. Stage 13's historical 11.12 tok/s has no native token trace, so its precise corrected rate is unknown. If its first batch was one token, the corresponding arithmetic would be 11.03 tok/s; that is an unverified conditional, not a replacement result.

A third cold 128-token capture enabled both traces so output IDs and complete decode cycles could be joined. The native analysis of public request `1` found:

| Measure | Result |
|---|---:|
| Cycles / emitted output IDs | 43 / 128 |
| Sum of inclusive cycle command wall | 38,976.986 ms |
| Ratio-of-sums decode rate (`128 / sum(cycle wall)`) | **3.284 tok/s** |
| Median / p95 cycle wall | 902.603 / 1,439.065 ms |
| Sum of GPU command spans | 38,843.030 ms |
| Sum of contained host-wait spans | 33,997.552 ms |
| Host-wait sum / GPU-command-span sum | 87.53% |
| Accepted draft proposals | 84 |

`host_wait_ns` is contained in `gpu_command_span_ns`; these values must not be added or subtracted and the remainder is not asserted to be shader-only time. The host-wait metric does not identify a physical SSD read by itself. Physical disk counters were not sampled. Request timing and exact cycle IDs are in the native traces; analysis used `IQ3BaselineAnalysis.token_request`, `cycle_trace`, and `reconcile_cycles!`.

Interpretation correction (2026-11-01): the 3.284 tok/s result is for a 5.5 GiB **shared-pool** configuration. It does not falsify Stage 13/15's approximately 10–11 tok/s **isolated-pool, 9.2 GiB** receipts. Those configurations cannot be compared as if they were one arm. The last-command 56.4 ms value still cannot establish full-cycle or shader-only throughput. A separate native-traced 9.2 GiB reproduction and source/device read attribution are in `t7.3e-high-cache-native-20261101.md`.

## 9.2 GiB startup screen

The isolated 9,200 MiB configuration eventually announced Ready just as its process was stopped; no request was sent. System swap rose from 3,157.81 MiB to 3,835.25 MiB during the startup interval (about +677 MiB), so this is not an acceptance run and provides no speed result. A prior isolated 5,500 MiB attempt failed preflight because its smallest per-block store required 8,531 MiB. No 9.2 GiB throughput comparison is available.

## 8.6 GiB startup screen

The isolated 8,600 MiB configuration loaded 7,690 MiB into 3,840 routed-expert slots and reached Ready at 8K context. At that point `/status` reported `memory_pressure=warning`; `footprint -p` reported approximately 15 GiB process footprint. System swap rose from 3,491.25 MiB before launch to 3,663.12 MiB before shutdown (+171.87 MiB). No request was sent. This configuration therefore produced no speed result and failed the zero-swap/normal-pressure gate in this host state. `SPLASH_FORCE_LOAD=1` was set, but the native 18 GiB process footprint guard remained active.

## Limits and conclusion

This short screen is not the R8 acceptance suite: it is greedy, only 128 output tokens and does not meet T2 exactness gates. Its 5.5 GiB shared-pool result is a separate configuration and does not refute high-cache receipts. The 8.6/9.2 GiB runs did encounter warning memory pressure and swap growth, but that does not prove cache capacity alone caused it. Follow-up native traces now measure the 9.2 GiB configuration; see `t7.3e-high-cache-native-20261101.md`.

Artifacts: `native-cycle-screen-20261101/`. The token and cycle traces each end with complete, nontruncated records. Raw capture SHA-256s and native trace SHA-256s are recorded in the directory's files and can be recomputed with `shasum -a 256`.
