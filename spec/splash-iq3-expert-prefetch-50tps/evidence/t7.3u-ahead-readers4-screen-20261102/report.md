# T7.3u — Four versus eight ahead readers

## Result

Four ahead readers did not improve decode throughput. The four warm, unsampled `/status` rate captures from the alternating 4/8/4/8 process screen were:

| Ahead readers | Warm native tok/s | Cold native tok/s | Warm median | Warm range |
|---:|---:|---:|---:|---:|
| 4 | 10.928, 10.782 | 11.417, 11.276 | 10.855 | 10.782–10.928 |
| 8 | 10.829, 11.114 | 11.064, 11.442 | 10.971 | 10.829–11.114 |

The warm ranges overlap; the median difference is about −1.1% for four readers, within run variation. Keep the default of eight. All eight receipts count 128 native output tokens, exclude TTFT by using `/status.decode_output_tokens` and `decode_wall_ms`, disable synchronous disk sampling, and produce the same 715-byte reasoning text hash: `a628c0f7430e7466a047ec72ddb84a0f7019007e5fc9b1a4ed977eb69401cb16`.

## Configuration and provenance

Same pinned source/binary, model, prompt SHA-256 `5ecf095c675197be371a2a77faff90d817a0a3ad059d97c3523711a3f3efedd6`, greedy seed 42, 128-token cap, 9,200 MiB expert memory, INT8 KV/FP32 state, DFlash, ARC/isolated, overlap/staged, bounded:1 and prefetch limit 1. Only `SPLASH_AHEAD_READERS` changed between 4 and 8. Per-arm receipts and raw SSE bodies are adjacent. Server logs showed memory growth paused before Ready; per-run footprint and swap deltas were not captured, so this is not resource acceptance.

## Host-step and source-byte counters

For one 4-reader warm request, summed `host_steps.work_ms.total` was 8,329.6 ms; demand source bytes were 22.530 GB; prefetch was 5.776 GB, of which 3.044 GB later useful and 2.731 GB unused. The adjacent 8-reader status delta spans two warm requests: averages per request were 8,158.5 ms host work, 22.594 GB demand, 5.477 GB prefetch, 2.873 GB useful and 2.603 GB unused. These counters do not identify physical SSD traffic or shader time. Reducing the ahead-reader count changed neither host work nor source demand enough to explain the gap.

## Decision

Close the worker-count screen without a runtime change. The valid native measurement remains near 11 tok/s. The next experiment should target memory/page-cache behavior or compulsory expert-source demand, rather than another small change to ahead-reader count. This result does not establish 50 tok/s impossibility.
