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

## T5.1 — Byte-weighted DFlash candidate screen

The complete short slot trace was joined to the validated feature/route pairs using the existing Splash joiner from source commit `c096d3554518b9a104cc6b664f966c67af7f4c3e`. The joiner verified 235 prediction records / 1,880 rows. The evaluator filtered slot `route_miss` events to decode routes (prefill reused request/cycle IDs), joined each actual miss to its same-request/cycle/block prediction, and required feature time < miss time. It excludes candidate experts already published or with a source read in flight at feature time. Per-expert source sizes are the sum of unique observed `(block,pool,expert,projection,piece_from)` read extents; repeated extents are counted once. Unsplitable or conflicting extent groups remain unknown. Full machine-readable output: `cold-byte-transfer.json`.

| Row-wise DFlash shortlist | Known-size cold-miss byte recall | Known-size byte precision | Known candidate-size key coverage | Known candidate bytes issued in replay |
|---:|---:|---:|---:|---:|
| 1 | 7.25% | 89.60% | 87.0% | 0.536 GB |
| 2 | 13.44% | 84.80% | 84.8% | 1.049 GB |
| 4 | 27.57% | 78.24% | 83.5% | 2.331 GB |
| 8 | 50.11% | 64.46% | 79.3% | 5.143 GB |
| 10 | 59.90% | 60.27% | 76.9% | 6.575 GB |

Across the five decode cycles, the trace has 3,462 distinct miss keys; 3,140 have usable source-byte sizes, totaling 6.615 GB of logical ExpertStore extents. At top-10, 1,887 known-size misses match, covering 3.963 GB; 40.1% of the known miss bytes remain unmatched. Another 942 proposed cold candidate keys lack a trustworthy size, so the 60.27% precision is conditional on known sizes and overstates precision if those unknown candidates are waste. The matched bytes are a maximum candidate overlap under perfect timely admission, not bytes saved: a successful prefetch still reads the same source extent, only earlier. No service contention, staging pressure, speculative eviction, OS-cache physical I/O, or prefetch-induced rereads are modeled.

This screen rejects simply widening row-wise DFlash top-k as a path to 50 tok/s. At k=10 it proposes 6.575 GB of known cold extents to cover 3.963 GB of known misses, while missing 2.653 GB; its feature scores alone do not produce the required high coverage at a useful byte budget. In the same trace, native decode throughput is 10.718 tok/s (2.986 s for 32 output tokens); 50 tok/s requires 640 ms for 32 tokens. The 6.615 GB extent total would correspond to 10.34 GB/s over that target interval if it all remained required during decode. This is a logical extent calculation, not an SSD bandwidth measurement; the work may overlap with compute or be served from OS cache. A different mechanism must substantially reduce compulsory demand traffic, improve cache reuse, or expose enough earlier service without excessive speculative work.

Reproduction (the joiner expects uncompressed JSONL; temporary expansion was under `/tmp`):

```sh
D=spec/splash-iq3-expert-prefetch-50tps/evidence/t4-predictor-capture-20261102
TMP=$(mktemp -d /tmp/iq3-t41-join.XXXXXX)
gzip -dc "$D/short-features.jsonl.gz" > "$TMP/features.jsonl"
gzip -dc "$D/short-routes.jsonl.gz" > "$TMP/routes.jsonl"
gzip -dc "$D/short-decode.jsonl.gz" > "$TMP/decode.jsonl"
ruby /private/tmp/splash-s2-integrated/dev/tools/expert_predictor_join.rb \
  "$TMP/features.jsonl" "$TMP/routes.jsonl" "$TMP/decode.jsonl" \
  --output "$TMP/pairs.jsonl"
ruby spec/splash-iq3-expert-prefetch-50tps/tools/iq3_cold_byte_transfer.rb \
  "$TMP/pairs.jsonl" "$D/short-slots.jsonl.gz" > "$D/cold-byte-transfer.json"
ruby spec/splash-iq3-expert-prefetch-50tps/test/iq3_cold_byte_transfer_test.rb
```

The focused suite passes 4 tests / 23 assertions. Fail-first checks: disabling decode-phase filtering made the prefill-alias fixtures error on an impossible timestamp; disabling the causal timestamp guard made the late-feature test fail (`expected Error but nothing was raised`); disabling in-flight exclusion made the budget test report 500 rather than 300 proposed bytes. The short request remains a trace-on 32-token exploratory workload, not an acceptance or generalization result.

## T5.2 — Prior-cycle same-layer route-history baseline

The same-cycle previous-block route is too late for this predictor point: for a prediction of block `b+1`, its feature timestamp precedes completion of the target route for block `b`. The only evaluated history baseline here uses the most recent completed route set for the **same target block** in the immediately preceding decode cycle. It groups by request and lane, ranks prior-cycle experts by route frequency with expert-ID tie breaks, and requires the prior target-route timestamp to precede the current feature. First-cycle transitions have no such history and are omitted from the paired comparison.

There are 188 comparable transitions; 47 cycle-zero transitions have no history. The table compares both policies on those same 188 transitions. History candidates are capped at the DFlash transition's unique candidate count; where the prior route's distinct expert universe is smaller, its actual count is shown.

| DFlash row top-k | DFlash unique candidates | History unique candidates | DFlash known-miss byte recall | History known-miss byte recall | History cold bytes proposed | History resident-then-missed bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,054 | 1,054 | 6.26% | 0% | 0 | 0 |
| 2 | 1,941 | 1,941 | 11.82% | 0% | 0 | 0 |
| 4 | 3,598 | 3,598 | 24.75% | 0% | 0 | 0 |
| 8 | 6,773 | 6,490 | 46.95% | 0% | 0 | 0 |
| 10 | 8,241 | 7,286 | 56.28% | 0% | 0 | 0 |

The previous-cycle route set contributes no cold candidates for new reads and matches none of the later decode misses in this trace. It also has zero resident-then-missed bytes, so this sample provides no cache-protection opportunity for those route identities. At k=8 and k=10, the history universe is smaller than DFlash's unique-candidate budget. This rejects immediate previous-cycle same-layer route reuse as a useful miss-prediction baseline for this sample; it does not reject longer history, a different predictor, or other cache policies.

The machine-readable comparison is in `cold-byte-transfer.json` under `equal_budget_history_comparison`. The suite now passes 6 tests / 31 assertions. Fail-first disabling the predecessor timestamp condition caused the future-history fixture to be scored (`Expected: 0, Actual: 1` comparable transitions). A separate source audit confirmed same-cycle previous-layer features can precede the route, so no future label is used.
