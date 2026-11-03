# T5b reverse-direction replay: run1

Date: 2026-11-03. This is an offline sensitivity replay on the same two
requests captured in T3 run1. It is not a new prompt or an independent live
measurement.

## Replay

The equal-byte allocator trains on request 2 (256 generated outputs) and is
scored against request 1 (1,024 generated outputs), reversing the earlier
request-1-to-request-2 experiment. It uses the same 9,425,928,192 B live arena
budget, exact aligned arena sizing, 512-slot layout floors and training-only
greedy heuristic.

| Replay | Held-out source-payload route-miss proxy |
|---|---:|
| Live current policy, observed request-1 route misses | 262,858,009,600 B |
| Candidate LRU, warm with request-2 training access | 278,104,371,200 B |
| Candidate LRU, cold before request-1 | 278,104,371,200 B |

The candidate is 5.80% worse than the live route-miss payload proxy. Candidate
arena use was 9,424,420,864 B (1,507,328 B below the live budget). Warm seeding
from request 2 did not change the held-out result at byte precision.

Together with the forward replay (request 1 training, request 2 held out; 3.40%
worse), both directions fail to show a gain for this table-building heuristic
on these two prompts. Since the same two prompts are reused, this is a
sensitivity check, not a third independent sample and not proof that live ARC
is globally optimal.

## Limits and reproduction

All misses are source-payload proxies, not measured device reads. The replay
omits source-ready payloads, physical-I/O amplification, read deadlines,
leases, staging and scheduling. The allocation is a greedy heuristic, not an
optimum.

```sh
ruby spec/splash-iq3-read-ahead-42-47tps/tools/t5_equal_bytes_replay.rb \
  spec/splash-iq3-read-ahead-42-47tps/evidence/t3-traces/run1/slots.jsonl.gz \
  spec/splash-iq3-read-ahead-42-47tps/evidence/t3-traces/run1/status-after-1.json \
  spec/splash-iq3-sustained-42-47tps/evidence/t0.3-memory/layout-inputs.json \
  --train-request 2 --heldout-request 1
```

Full output is in `run1-reverse-equal-byte-result.json`.
