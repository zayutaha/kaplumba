# T3 saved Studio sequence — reclaim decision trace

## Setup and restoration

- Stopped the original Splash process once, as previously authorized for this benchmark, and started one diagnostic Splash process. The Studio gateway stayed on port 18821 and backend stayed on 9321.
- Diagnostic build: `src-18d2e1eee1a51f837edd3d513744903d3178d2627b2e13bbb7a87a93a24b6c93`; BF16 KV, 8 GiB expert cache, 17 GiB limit, 17,408 context, one concurrent request.
- After the four requests, stopped the diagnostic server and restored the packaged original Splash binary. `/status` reports ready at `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`, BF16 KV, 8 GiB expert cache, 17 GiB limit. Studio gateway GET returned 200. No second model process ran.

## Replay

Sent the four exact request bodies captured from the Studio option-toggle sequence at `spec/inkling-studio-options-visuals/evidence/t1e-20261129/request-bodies.json`, serially through `http://127.0.0.1:18821/v1/chat/completions`. The reproducible stream driver is `bench/replay_saved_sequence.mjs`; raw responses are in `evidence/t3/saved-sequence.sse.log`.

| Request | Prompt tokens | Cached | Lost state | TTFT | Decode tok/s |
|---|---:|---:|---|---:|---:|
| 1 | 2,948 | 0 | no | 5.33 s | 54.5 |
| 2 | 2,988 | 2,944 | no | 0.25 s | 60.7 |
| 3 | 3,005 | 0 | yes, prefix 2,944 | 5.15 s | 62.7 |
| 4 | 3,022 | 0 | yes, prefix 2,912 | 4.97 s | 61.1 |

All four requests returned HTTP 200 and SSE `[DONE]`. The gateway served the original Studio HTML before and after the replay (137,146 bytes each); the replay used the actual saved Studio API bodies. These decode numbers are incidental and not a speed acceptance run.

## What the trace proves

The complete trace is `evidence/t3/lifecycle.jsonl`: 69 records, 11,009 bytes, no `trace_incomplete` marker.

- Request 1's state at 2,912 tokens was cut for memory and rejected as unavailable; a 2,944-token state was published.
- Request 2 reused the 2,944-token state. Reclaim then removed block 92 at 2,944 tokens.
- Request 3 could not resume and reported `lost_state=true`, with a 2,944-token matching prefix.
- Request 3 later published a 2,912-token state. During reclaim, the diagnostic event recorded candidate block 283 with leased descendant 286, `unrelated_eligible=false`, and `chosen=true`; `state_reclaim` then removed block 283 at 2,912 tokens. This proves T5 did not protect the common state because its policy requires an unrelated eligible victim.
- Request 4 could not resume and reported `lost_state=true`, with a 2,912-token matching prefix.

This is direct evidence for one memory-neutral policy gap. It does not explain the earlier 2,912-token capture cut, which is a separate cache-admission/capture issue. Do not claim that changing T5 alone will eliminate every re-prefill.

## Next implementation boundary

The event confirms that the T5 reclaim preference should consider any other reclaimable state, including one on the same conversation branch, while preserving fallback when all candidates are protected. A separate spec is required before changing policy. The initial capture cut at 2,912 needs a separate source audit or event that identifies why the capture could not be published.
