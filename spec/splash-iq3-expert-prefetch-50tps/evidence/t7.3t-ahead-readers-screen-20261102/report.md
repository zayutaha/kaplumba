# T7.3t — Ahead-reader concurrency screen

## Result

Changing `SPLASH_AHEAD_READERS` from 8 to 16 did not show a throughput improvement. On the same prompt, 128 greedy outputs, same pinned binary and all other recorded settings, the two **unsampled, warm-prefix** 8-reader runs measured 11.005 and 10.735 tok/s (median 10.870); the two 16-reader runs measured 10.526 and 10.867 tok/s (median 10.697). Their ranges overlap. Treat this as a small, inconclusive directional screen, not a demonstrated regression or speedup. Do not adopt 16 as a performance change.

All four compared runs used the native `/status` delta `decode_output_tokens / decode_wall_ms`, so TTFT is excluded and SSE event timing is not the throughput clock. The capture tool's synchronous SSD sampler was disabled (`--storage-device none`) for these four runs. Each emitted 128 tokens and the extracted reasoning text SHA-256 was identical: `a628c0f7430e7466a047ec72ddb84a0f7019007e5fc9b1a4ed977eb69401cb16` (715 UTF-8 bytes).

| Ahead readers | Warm native tok/s | Cold native tok/s | Warm median | Warm range |
|---:|---:|---:|---:|---:|
| 8 | 11.005, 10.735 | 10.629 | 10.870 | 10.735–11.005 |
| 16 | 10.526, 10.867 | 10.799, 11.356 | 10.697 | 10.526–10.867 |

The cold numbers are retained as diagnostics, not mixed into the warm comparison. They were first requests after separate server startups and had zero cached prompt tokens; warm runs had 64.

## Configuration and provenance

- Splash source: `/private/tmp/splash-s2-integrated`, commit `c096d3554518b9a104cc6b664f966c67af7f4c3e`.
- Binary: `/private/tmp/splash-s2-integrated-build/splash`, SHA-256 `0ab274aa55b381e6408072968db92d923d3f428482a1b479a92e8343dade602a`.
- Model: `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S`; INT8 KV, FP32 recurrent state, 9,200 MiB expert memory, 32 MiB PLE memory, context 8,192.
- Other settings held fixed: DFlash, overlap execution, ARC, isolated blocks, bounded:1, prefetch limit 1, weight no-cache off, staged MoE tile, force-load. Prompt SHA-256 `5ecf095c675197be371a2a77faff90d817a0a3ad059d97c3523711a3f3efedd6`; greedy, seed 42, max 128.
- Process order: 8 readers, 16 readers, 8 readers, 16 readers. One model process at a time. Every server logged `Memory: growth paused` before Ready. This screen did not capture a per-run OS footprint or swap delta, so it is not an R8 resource acceptance.
- Campaign receipts and raw SSE bodies for every capture are stored beside this report. `native-recheck-r1/r2/r3` are the earlier 8-reader recheck; the first two used the whole-device sampler and are excluded from the clean warm median. The later `readers8-*` / `readers16-*` receipts used `--storage-device none`.

## Diagnostic source counters

Adjacent `/status` snapshots provide one request delta for each arm. For the 8-reader warm run: expert host-step `work_ms.total` 8,336.4 ms; demand source bytes 22.812 GB; prefetch source bytes 5.582 GB, of which 2.947 GB later useful and 2.635 GB unused. For the 16-reader warm run: 8,776.4 ms; demand 23.921 GB; prefetch 5.804 GB, of which 3.149 GB later useful and 2.655 GB unused. These are ExpertStore source-byte counters, not physical-device I/O or process-attributed SSD bytes. The timings sum worker host-step work and are not shader or SSD service time. These single captures suggest 16 readers did not materially reduce exposed host work; they do not establish a causal mechanism.

## Interpretation and next step

The native measurement clock is not the source of the 50 tok/s gap in these captures: three warm, unsampled checks remain around 10.7–11.0 tok/s. The earlier 35–50 tok/s “pure GPU” interpretation remains invalid as end-to-end throughput. Sixteen ahead readers did not materially change the bottleneck. Keep the default 8. Next screen a lower bounded concurrency only if it reduces demand-side tail wait without lowering timely readiness; otherwise prioritize the larger measured source of delay, expert demand volume/cache policy. This result does not establish that 50 tok/s is impossible.
