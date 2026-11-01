# IQ3-S causal predictor capture: initial transfer audit

## Scope and throughput measurement

Two trace-enabled captures were collected from the pinned IQ3-S target: an 83-token prompt and a prompt-disjoint 901-token prompt, each generating 32 output tokens. The native `/status` request counters are the throughput source for this audit: `decode_output_tokens / decode_wall_ms`, including all work on the decode path and excluding prefill/TTFT. They report 32 tokens in 2985.603 ms (10.718 tok/s) and 32 tokens in 2995.655 ms (10.682 tok/s), respectively. These are diagnostic trace-on measurements, not production performance claims. The SSE final-chunk field reports 10.357 and 10.322 tok/s; it is a separate transport-side timing and is not substituted for native decode throughput.

This measurement does not infer throughput from GPU kernel time, a single cycle, generated-event timestamps, or source-byte counters. The 50 tok/s target means 20 ms per output token across the complete native decode interval. The two captures are roughly 5x slower than that target.

## Capture integrity and joins

The captures used separate prompts and the same pinned build/model/configuration. Both token traces contain 32 output IDs and match the token arrays in the corresponding decode traces. The short capture has complete route, predictor, decode, token, and slot traces. The medium route, predictor, decode, and token traces are complete; its slot trace reached the configured 512 MiB cap and reports `truncated=true`, so it is excluded from cache-state analysis.

For the short trace, 1,880 active predictor feature rows join uniquely to actual next-block route labels; all predictor timestamps precede their joined demand routes and all 235 prediction records pass score-control checks. For the medium trace, 1,786 active rows join; all are early, none are late or missing, and all 282 prediction records pass score-control checks. Only active verify rows are included.

## Early-router top-k route transfer

The table measures the union of experts proposed by the previous-block router's top-k scores against the union of actual next-block route labels. It is not a cache hit rate, cold-byte recall, deadline-ready rate, or predicted speedup.

| Capture | k | Proposed union | Actual union | Intersection | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| short | 1 | 1,279 | 9,987 | 1,211 | 94.68% | 12.13% |
| short | 2 | 2,339 | 9,987 | 2,151 | 91.96% | 21.54% |
| short | 4 | 4,305 | 9,987 | 3,761 | 87.36% | 37.66% |
| short | 8 | 8,092 | 9,987 | 6,126 | 75.70% | 61.34% |
| short | 10 | 9,858 | 9,987 | 6,938 | 70.38% | 69.47% |
| medium | 1 | 1,217 | 9,762 | 1,155 | 94.91% | 11.83% |
| medium | 2 | 2,270 | 9,762 | 2,114 | 93.13% | 21.66% |
| medium | 4 | 4,173 | 9,762 | 3,726 | 89.29% | 38.17% |
| medium | 8 | 7,879 | 9,762 | 6,200 | 78.69% | 63.51% |
| medium | 10 | 9,625 | 9,762 | 7,022 | 72.96% | 71.93% |

Transfer is consistent across these two prompts, but even top-10 misses about 28–31% of the route union while proposing nearly the whole actual union. The result does not justify admitting top-10 candidates to a constrained cache, and does not establish that a learned ranker can improve useful source bytes or hit deadlines.

## Interpretation and next measurement

The captures validate causal feature/label alignment for this pair and provide a held-out prompt check. They do not yet satisfy T4: cache-state analysis is unavailable for the medium capture, proposal identities/readiness are not joined to exact source extents and deadlines, and two prompts are not a representative generalization set.

The next useful step is an offline evaluation on these joined rows that scores the actual per-transition candidate sets under the existing finite-slot, shared-service, staging, and deadline model. Report per-output source extent bytes avoided, demand-ready hits, late bytes, candidate admissions, and exact target route coverage. Keep cache state from the complete short trace only, and collect a smaller-cap or narrower medium slot trace before using medium cache outcomes. A model/GPU rerun is not needed to establish these offline quantities. Any throughput claim still requires trace-off, native `decode_output_tokens / decode_wall_ms` measurements on matched A/B/A/B arms with the same prompt, output length, cache state, and runtime configuration.

## Receipts

Raw and compressed traces, native status snapshots, request receipts, and server logs are in this directory. The medium slot trace is retained for provenance but must not be used for cache conclusions because its footer marks truncation. Both runs were trace-enabled, so their tok/s values are diagnostic and should not be compared directly with trace-off candidate screens.
