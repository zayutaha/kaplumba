Typing ahead made follow-ups slower: median TTFT rose by 950 ms (40 words) and 647 ms (200 words).
Answers were repeatable within each mode, but type-ahead and sabotage answers did not match base.
Next: T3b needs true prefill-only lane support; `max_tokens=1` emits and commits a token.

# T3a type-ahead feasibility

Reference binary, splash-chat environment, greedy preset for every request; 3 reps. Each mode/size/rep used a fresh
server. TTFT is send-to-first non-empty content/reasoning delta. The follow-ups contain exactly 40 or 200 whitespace
separated corpus words plus the same question; `new` below is measured usage (`prompt_tokens - cached_tokens`).

| Corpus words | TTFT base, median [rep1, rep2, rep3] ms | TTFT type-ahead, median [reps] ms | TTFT sabotage, median [reps] ms | Real new tokens A/B/C | Real cached tokens A/B/C | Hidden request wall, type-ahead / sabotage (median [reps]) | Prompt tokens left after Enter A/B/C |
| ---: | --- | --- | --- | --- | --- | --- | --- |
| 40 | 3544 [3544, 3574, 3344] | 4493 [4493, 4470, 4507] | 4502 [4590, 4479, 4502] | 82 / 209 / 209 | 415 / 288 / 288 | 3.36s [3.54, 3.36, 3.34] / 3.42s [3.42, 3.32, 3.43] | 82 / 209 / 209 |
| 200 | 5796 [5796, 5936, 5695] | 6443 [6629, 6413, 6443] | 6130 [6254, 6064, 6130] | 387 / 514 / 514 | 415 / 288 / 288 | 5.65s [5.68, 5.64, 5.65] / 5.59s [6.02, 5.59, 5.52] | 387 / 514 / 514 |

A=base, B=type-ahead, C=sabotage. TTFT medians are rounded to the nearest millisecond. On the measured median,
type-ahead was +950 ms for 40 words and +647 ms for 200 words; sabotage was +958 ms and +334 ms. Hidden max_tokens=0
was rejected (HTTP 400/422); retrying with max_tokens=1 produced content in all six hidden requests. The hidden request's
usage was prompt/cached/new = 495/415/80 (B40), 494/415/79 (C40), 800/415/385 (B200), and 798/415/383 (C200).

## Identity checks

The md5 comparison self-test passed: flipping one character changed the digest. Base answers were identical across all
three reps for each size. Identity between base, type-ahead, and sabotage failed for every rep/size; sabotage answers
matched type-ahead answers but not base.

| Size | Rep | Base md5 | Type-ahead md5 | Sabotage md5 | Base = B = C |
| ---: | ---: | --- | --- | --- | --- |
| 40 | 1 | `90d63fed5803513f991bedeb9362b775` | `7285bd29ad1adf54044884dd45eabfe0` | `7285bd29ad1adf54044884dd45eabfe0` | FAIL |
| 40 | 2 | `90d63fed5803513f991bedeb9362b775` | `7285bd29ad1adf54044884dd45eabfe0` | `7285bd29ad1adf54044884dd45eabfe0` | FAIL |
| 40 | 3 | `90d63fed5803513f991bedeb9362b775` | `7285bd29ad1adf54044884dd45eabfe0` | `7285bd29ad1adf54044884dd45eabfe0` | FAIL |
| 200 | 1 | `082f22fad7840a996ef7e9937759e765` | `1a378b9490812515cae0c2e2c9cd5a12` | `1a378b9490812515cae0c2e2c9cd5a12` | FAIL |
| 200 | 2 | `082f22fad7840a996ef7e9937759e765` | `1a378b9490812515cae0c2e2c9cd5a12` | `1a378b9490812515cae0c2e2c9cd5a12` | FAIL |
| 200 | 3 | `082f22fad7840a996ef7e9937759e765` | `1a378b9490812515cae0c2e2c9cd5a12` | `1a378b9490812515cae0c2e2c9cd5a12` | FAIL |

## Rewind, prefill, and next work

- After the cut partial or sabotage, the real request reported `cached_tokens=288` (9 × 32); base reported 415. This
  matches the 32-token published-page granularity in `Engine.cpp` around lines 2727–2775, although only usage/Done logs
  were available here.
- The one-token hidden request emitted content and logged `output 1`; it did not leave the real request able to reuse
  the typed prefix. Real cached tokens fell from 415 (base) to 288 and new prefill rose from 82 to 209 (40 words), or
  387 to 514 (200 words).
- `SPLASH_TTFT_TRACE=1` was set, but the reference binary/server emitted zero `TTFT_TRACE` prefill records in all 18
  logs. `Done` lines were present; their input-minus-cached values give the estimates above, not engine trace rows.
- T3b needs a prefill-only request path that accepts zero generated tokens, samples/emits nothing, and keeps the exact
  stable partial prefix available for the real request. The server must submit the partial without adding its answer
  to conversation history; the engine must preserve/reuse the partial prefix and rewind to a valid page on edits.
- Failure/gotcha: max_tokens=0 is unsupported; max_tokens=1 both emits and mutates the kept lane. The measured fallback
  is slower and fails answer identity, so it is not a viable substitute for T3b support.

Raw per-case answers, usage, hidden request metadata, and checksums are in `raw_results.json`; each case directory has
its server log and `result.json`.
