# T5a equal-byte replay: run1

Date: 2026-11-03. This is a bounded offline replay of the existing T3 trace,
not a live performance result and not T5 completion.

## Replay

`tools/t5_equal_bytes_replay.rb` builds the allocation from request 1's prefill
and decode routes, then evaluates request 2's decode routes. Request 2's prefill
is applied before its decode in both the warm and cold replay. The candidate
uses a greedy marginal source-byte heuristic, exact per-layout source payload
sizes, and exact aligned arena sizing. Every layout has at least 512 slots.

The training-derived table used **9,425,862,656 B** of the live table's
**9,425,928,192 B** arena budget (65,536 B slack). On held-out request 2:

| Layout | Live slots | Candidate slots | Source bytes/expert |
|---:|---:|---:|---:|
| 0 | 512 | 512 | 2,662,400 |
| 1 | 637 | 562 | 2,329,600 |
| 2 | 512 | 512 | 1,868,800 |
| 3 | 990 | 988 | 2,176,000 |
| 4 | 320 | 512 | 1,715,200 |
| 5 | 1,061 | 865 | 1,971,200 |
| 6 | 353 | 522 | 1,510,400 |

Candidate slots total 4,473 versus 4,385 in the live table; the byte totals
remain comparable because layouts have different aligned slot costs.

| Replay | Source-payload route-miss proxy |
|---|---:|
| Live current policy, observed decode route misses | 64,662,835,200 B |
| Candidate LRU, warm from request 1 and request 2 prefill | 66,861,056,000 B |
| Candidate LRU, cold before request 2 prefill | 66,867,916,800 B |

The candidate is **3.40% worse** than the observed live miss-payload proxy.
Warm reuse across these two different prompts saves only 6,860,800 B in the
candidate replay. This rejects the current request-1-derived table as a
generalizing improvement on this held-out prompt. It does not establish that
the live replacement policy is globally optimal.

## Reproduction and limits

```sh
ruby spec/splash-iq3-read-ahead-42-47tps/test/t5_equal_bytes_replay_test.rb
ruby spec/splash-iq3-read-ahead-42-47tps/tools/t5_equal_bytes_replay.rb \
  spec/splash-iq3-read-ahead-42-47tps/evidence/t3-traces/run1/slots.jsonl.gz \
  spec/splash-iq3-read-ahead-42-47tps/evidence/t3-traces/run1/status-after-1.json \
  spec/splash-iq3-sustained-42-47tps/evidence/t0.3-memory/layout-inputs.json
```

The live number is a route-miss payload proxy; route misses may already have
source-ready payloads and are not physical SSD reads. The candidate replay
models LRU residency only: no I/O deadlines, staging leases, page amplification,
prefetch, or scheduler costs. One held-out prompt is not enough to accept a
cache policy. Full JSON output is in `run1-equal-byte-result.json`.

Fail-first sensitivity: replacing the cache key `[block, expert]` with `expert`
alone made `test_block_and_layout_are_part_of_the_resident_key` fail: expected
`{0=>3, 1=>1}`, got `{0=>1, 1=>1}`. The correct key was restored and the focused
suite passed 10 tests / 32 assertions.
