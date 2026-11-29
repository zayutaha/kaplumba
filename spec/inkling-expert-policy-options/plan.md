# Plan

## Data flow

Use the captured trace and `inkling-expert-sizes.json` as immutable inputs. Keep warmup and request sequence ranges intact so a policy can be trained only from events preceding its scored range. Compare routed-ID hit/miss counts and prepared/packed byte proxies. Use the existing measured 4-reader disk rate and decode-sized read latency as bounds, not as a replacement for a model-backed timing run.

```text
captured routes + exact layer ledger
                |
                v
  LRU / per-layer / learned pins
                |
                v
 prepared residency + packed-miss proxy
                |
                +---- compare with measured I/O/decode deadline
```

## Touchpoints

- `spec/inkling-joint-performance/evidence/live-route-trace-20261130/routes.log`: real route and missing-ID events; store 1, sequence 1–10,258.
- `spec/inkling-joint-performance/evidence/live-route-trace-20261130/replay.json`: current 2.5/3.3 GB LRU comparisons.
- `spec/inkling-joint-performance/inkling-expert-sizes.json`: packed and prepared bytes by block.
- `spec/inkling-joint-performance/replay_routes.rb` and `test_replay_routes.rb`: existing stage-aware LRU and its tests.
- `spec/inkling-joint-performance/feasibility.md`: 3.3 GB planning remainder, 4.8 GB/s sequential layer read, and 44 ms one-miss-per-layer decode-sized screen.
- New deliverable: `research.md` with candidate policy comparisons and recommendation. No product source files are in scope.

## Sequence

1. Verify trace integrity and rerun existing Ruby tests.
2. Compare policies using only past route information for each scored range; label oracle analyses separately.
3. Translate miss-byte totals into optimistic disk-time lower bounds using the measured contiguous-read rate; compare against observed sampled decode duration and cycle budget.
4. Write a go/no-go recommendation and prototype acceptance tests.

## Requirement mapping

- Requirements 1 and 2 → tasks R1 and R2 in `tasks.md`.
- Requirements 3 and 4 → tasks R2 and R3.
- Requirement 5 → task R4.
