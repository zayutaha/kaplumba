# T9 live Studio cache acceptance

## Setup

- Replayed the four saved Studio request bodies (with the recorded `seed: 42`) sequentially through the existing gateway at `127.0.0.1:18821`, using one model process at a time and the same model, 17 GiB limit, 17,408 context, BF16 KV, 8 GiB expert cache, and no disk cache.
- Three original/candidate pairs were completed, plus a fourth pair for exact byte-level footprint comparison. Each run began with a fresh engine process. All 28 requests returned HTTP 200.
- Original build: `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`.
- Candidate T8 build: `src-163c9bca4d17094794180281152d73fe59e70c03ab29dcd2319e54713db81ce4`. Exact reused `splash.metallib` and `host-step.metallib` hashes match the T7 verified libraries.

## Results

| Run | Original request 4 | T8 request 4 | Visible answer |
|---|---|---|---|
| 1 | 0 cached, `lost_state=true` | 2,912 cached, `lost_state=false` | `READY` in both |
| 2 | 0 cached, `lost_state=true` | 2,912 cached, `lost_state=false` | `READY` in both |
| 3 | 0 cached, `lost_state=true` | 2,912 cached, `lost_state=false` | `READY` in both |
| 4 | 0 cached, `lost_state=true` | 2,912 cached, `lost_state=false` | `READY` in both |

Request 4's prompt contained 3,022 tokens. T8 processed only the 110-token suffix after the retained shared head. Its measured TTFT was about 0.4–0.5 seconds, versus 4.9–5.0 seconds on the original build. Request 3 still reported a lost-state miss in both builds; T8's proven improvement is retaining the head for request 4 and later reuse.

Visible response text was identical on all checked requests. Hidden reasoning and sampled token counts varied, as expected for this seeded sampling mode. This is a cache-path correctness check, not a broad quality benchmark.

Exact `/usr/bin/footprint -f bytes --noCategories` after the fourth sequence:

- Original: `phys_footprint=13,849,251,584` bytes; peak `14,198,230,784` bytes.
- T8: `phys_footprint=13,848,006,424` bytes; peak `14,184,206,224` bytes.
- Candidate was 1,245,160 bytes lower at the final sample and 14,024,560 bytes lower at peak. This shows no measured footprint increase for this replay. The cache's retained state byte count and allocation were identical after the fourth sequence: 9,142,272 and 57,573,376 bytes.

Request 4 sampled decode readings were variable: original 56.8, 56.1, and 62.5 tok/s; T8 61.1, 58.7, and 55.5 tok/s. These overlap and do not show a reliable decode speedup. The 100 tok/s decode goal and 1,000 tok/s cold-prefill goal remain unmet.

## Evidence files

- `evidence/t8/request-bodies.jsonl`
- `evidence/t8/{baseline,candidate}-r{1,2,3,4}-request{1,2,3,4}.sse` and matching HTTP headers
- `evidence/t8/status-{baseline,candidate}-r{1,2,3,4}-after.json`
- `evidence/t8/footprint-{baseline,candidate}-r4-{before,after}.txt`
- `evidence/t8/footprint-{baseline,candidate}-r1-after.txt`
- `evidence/t8/status-restored.json`

The original backend was restored after the candidate runs. It reports the original build ID, and the existing Studio gateway returns HTTP 200 with the installed UI page.
