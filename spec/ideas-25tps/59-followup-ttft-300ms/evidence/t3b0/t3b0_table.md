# T3b0 split-invariance results

**Early prefill lowered Enter-to-first-token time, but answer identity held only for d=32.** S0 median TTFT was 5.806 s; d=32 was 5.397 s with the same greedy answer, a 409 ms reduction. The near-end d=382 cut reduced median TTFT to 0.706 s but changed the answer. This moves prefill work before Enter; it does not remove that compute. Every split reused the exact requested prefix, but the other offsets changed the answer in all three reps. T3c/T3d should wait until the split-sensitive prefill math is isolated and corrected.

## Built and flag-off identity

`server/server.py` translates a private prefill marker to a zero-output score-only job when `SPLASH_TYPEAHEAD=1`; the engine accepts that exact marker only while the flag is enabled, keeps the lane at its exact end, and reuses it on the next real request. The flag defaults off. The final clean build’s flag-off S0 md5 equals the wt-58-int reference: `082f22fad7840a996ef7e9937759e765` == `082f22fad7840a996ef7e9937759e765` (`flag_off_reference.json`).

The harness formed each partial by asking the server for the full prepared prompt token IDs (including the prior assistant token splice) and slicing that exact sequence at `P0+d`. S0 measured `P0=415`; the full real prompt was 802 tokens. The prefill-only stream had no content and completion_tokens=0. Each real request reported `prompt_tokens=802` and `cached_tokens=P0+d`, confirming exact endpoint reuse.

## Identity results

Generated token IDs and first-token logits were not available through this response path, so the table compares streamed answer-text md5s only. TTFT is request-send to the first non-empty streamed content delta.

| Split policy | Rep | d | Answer md5 | TTFT ms | prompt_tokens | cached_tokens | vs S0 |
|---|---:|---:|---|---:|---:|---:|---|
| S0 none | 1 | 0 | `082f22fad7840a996ef7e9937759e765` | 5760 | 802 | 415 | PASS |
| S1 d=32 | 1 | 32 | `082f22fad7840a996ef7e9937759e765` | 5577 | 802 | 447 | PASS |
| S1 d=96 | 1 | 96 | `3ef3242fed67e8160f381d04462e65dd` | 5501 | 802 | 511 | FAIL |
| S2 d=64 | 1 | 64 | `127f80269b260cbfcc5b7fc88807ab0b` | 5499 | 802 | 479 | FAIL |
| S2 d=128 | 1 | 128 | `39928603fae4594dafa439eb14e3ec45` | 4950 | 802 | 543 | FAIL |
| S3 d=37 | 1 | 37 | `cff8a29e43fd348ea4d93797b3ee481c` | 5506 | 802 | 452 | FAIL |
| S4 d=382 (5 tokens remain) | 1 | 382 | `3ef3242fed67e8160f381d04462e65dd` | 706 | 802 | 797 | FAIL |
| S0 none | 2 | 0 | `082f22fad7840a996ef7e9937759e765` | 5806 | 802 | 415 | PASS |
| S1 d=32 | 2 | 32 | `082f22fad7840a996ef7e9937759e765` | 5360 | 802 | 447 | PASS |
| S1 d=96 | 2 | 96 | `3ef3242fed67e8160f381d04462e65dd` | 5398 | 802 | 511 | FAIL |
| S2 d=64 | 2 | 64 | `127f80269b260cbfcc5b7fc88807ab0b` | 5462 | 802 | 479 | FAIL |
| S2 d=128 | 2 | 128 | `39928603fae4594dafa439eb14e3ec45` | 5044 | 802 | 543 | FAIL |
| S3 d=37 | 2 | 37 | `cff8a29e43fd348ea4d93797b3ee481c` | 5438 | 802 | 452 | FAIL |
| S4 d=382 (5 tokens remain) | 2 | 382 | `3ef3242fed67e8160f381d04462e65dd` | 716 | 802 | 797 | FAIL |
| S0 none | 3 | 0 | `082f22fad7840a996ef7e9937759e765` | 5913 | 802 | 415 | PASS |
| S1 d=32 | 3 | 32 | `082f22fad7840a996ef7e9937759e765` | 5397 | 802 | 447 | PASS |
| S1 d=96 | 3 | 96 | `3ef3242fed67e8160f381d04462e65dd` | 5198 | 802 | 511 | FAIL |
| S2 d=64 | 3 | 64 | `127f80269b260cbfcc5b7fc88807ab0b` | 5294 | 802 | 479 | FAIL |
| S2 d=128 | 3 | 128 | `39928603fae4594dafa439eb14e3ec45` | 5292 | 802 | 543 | FAIL |
| S3 d=37 | 3 | 37 | `cff8a29e43fd348ea4d93797b3ee481c` | 5292 | 802 | 452 | FAIL |
| S4 d=382 (5 tokens remain) | 3 | 382 | `3ef3242fed67e8160f381d04462e65dd` | 667 | 802 | 797 | FAIL |

## Timing and sabotage

- S0 none: median real TTFT 5806 ms; hidden prefill wall not applicable; d=0.
- S1 d=32: median real TTFT 5397 ms; hidden prefill wall 1.71 s; d=32.
- S1 d=96: median real TTFT 5398 ms; hidden prefill wall 3.50 s; d=96.
- S2 d=64: median real TTFT 5462 ms; hidden prefill wall 3.07 s; d=64.
- S2 d=128: median real TTFT 5044 ms; hidden prefill wall 3.73 s; d=128.
- S3 d=37: median real TTFT 5438 ms; hidden prefill wall 2.31 s; d=37.
- S4 d=382 (5 tokens remain): median real TTFT 706 ms; hidden prefill wall 5.55 s; d=382.

- Sabotage (single rep): deliberately rewound the kept-lane position from 447 to the 32-token page at 416. The next request failed with `HTTP 503 {"error":{"message":"the inference engine stopped unexpectedly and is restarting; retry the request","type":"server_error","code":"runtime_unavailable"}}`; it produced no answer, so identity failed. Temporary sabotage code was removed and the final build was rebuilt cleanly. See `rep1_S1_d32_sabotage/server.log` and `result.json`.

## Split sensitivity and open issues

Only d=32 matched S0 x3. d=64, 96, 128, 37, and 382 failed x3. The answer md5 was repeatable within each tested split. d=32 is divisible by the GDN 16-token scan block, 8-row attention tile, 32-token cache page, and either 8/32-row expert tile; however, d=64/96/128 also failed despite being multiples of 32. Alignment alone is not a sufficient rule.

Code shows three prefill groupings that restart or change with a split. Runtime forms each part from `item.logicalPosition + offset` and its own `tokenCount` (`runtime/model/Runtime.cpp:2220-2234`). GDN scans those rows in 16-token blocks starting at local offset zero for each call (`runtime/metal/kernels/prefill/gdn.metal:6,112-120`; the row count reaches it through `runtime/ops/GDN.cpp:147-178` and `runtime/model/QwenTarget.cpp:290-302`). Attention rows are padded to the 8-row tile and block-list tile count is recomputed from each sequence’s rows (`runtime/metal/abi/ExecutionGeometry.h:23`, `runtime/ops/PagedAttention.cpp:574-596`). MoE chooses its prefill expert tile from the per-call row count (`runtime/ops/ExecutionPlans.cpp:48-60`, `runtime/ops/MoE.hpp:389-396`). These are code-supported candidate mechanisms; the experiment did not capture logits or isolate one kernel, so a single-kernel attribution is still open.

The 32-token cache page limits published cache blocks (`runtime/metal/abi/ExecutionGeometry.h:19`, `runtime/engine/Cache.cpp:409-426`). It does not explain these answer changes: the kept lane records its exact token position and resumes from it when the prompt matches (`runtime/engine/Engine.cpp:2672-2690,2728-2746,2762-2799`), and measured `cached_tokens` equals each exact split endpoint.

Other open issues: no first-token logit vector or generated token IDs were compared; no physical-memory measurement was collected; even the only identity-preserving split reduced median Enter TTFT by just 409 ms and remained far above the 300 ms goal. Do not proceed to type-ahead UI integration until split invariance is understood.
