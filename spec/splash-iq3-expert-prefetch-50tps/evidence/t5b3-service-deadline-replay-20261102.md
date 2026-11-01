# T5b.3 — finite service, staging and exact demand deadlines

Date: 2026-11-02. Offline replay only; no model process or GPU run.

## Input and method

Input: `evidence/t5a2-paired-128/slot-events.jsonl.gz`, SHA-256 `b7cd51f4e4aebda3e9e12af2a16057b366b05ce2d75cc758ab7b1587511e8936`. The adapter re-joins each decode `route_miss_source` to the exact subsequent source-read extents that finish before the expert's `slot_published`. It uses the source-miss timestamp as that demand's deadline and deduplicates read extents shared by multiple experts. It reproduces the T5b.3.1 inventory: 12,866 not-ready decode demands, 37,407 unique extents, 26,735,869,952 native source bytes, 51 decode cycles, 48 pools with 86 slots each.

The replay compresses the observed decode route timeline to 128 outputs at 50 tok/s (2.56 s), while leaving the service-rate assumption unchanged. It uses non-preemptive EDF, 32 concurrent readers sharing one aggregate byte rate, and reserves staging bytes for both active reads and completed extents held until their exact demand deadline. `previous_cycle` releases each extent at the prior observed decode-cycle end; cycle 0 releases at the first decode route. `decode_start` gives all target labels at the first decode route, a deliberately clairvoyant upper-bound release. Both are offline hypothetical schedules, not causal predictors.

The 86-slot limits are the actual per-pool capacities in this trace; the replay scores its observed miss set without changing replacement order. It does **not** predict cache evictions caused by newly scheduled prefetches, so it is optimistic on future resident-slot contention. Staging budgets (128 MiB through 1 GiB) are sensitivities, not claimed allocations in the binary. Service rates are sensitivities: 2.65 GB/s is the separate T7.3e whole-device observation and is not a measured per-process or sustained SSD rate. Native source-read bytes can be satisfied by the OS cache and are not physical-device byte counts.

## Results

All rows use 32 readers. The first table uses 128 MiB staging.

| Release assumption | Aggregate service | Late extents | Late native source bytes | Scheduled makespan |
|---|---:|---:|---:|---:|
| Previous cycle | 2.65 GB/s | 37,407 | 26.736 GB | 10.089 s |
| Previous cycle | 5 GB/s | 37,407 | 26.736 GB | 5.347 s |
| Previous cycle | 10 GB/s | 37,407 | 26.736 GB | 2.674 s |
| Previous cycle | 15 GB/s | 843 | 694.5 MB | 2.558 s |
| Previous cycle | 20 GB/s | 281 | 253.5 MB | 2.558 s |
| Previous cycle | 30 GB/s | 137 | 118.4 MB | 2.558 s |
| Decode start (clairvoyant) | 15 GB/s | 338 | 265.9 MB | 2.558 s |
| Decode start (clairvoyant) | 30 GB/s | 123 | 99.7 MB | 2.558 s |

With decode-start release at 15 GB/s, increasing staging from 128 MiB to 512 MiB reduced late bytes from 265.9 MB to 251.4 MB; increasing it again to 1 GiB made no further difference. At 30 GB/s the result stayed at 99.7 MB late for all three staging budgets. This indicates that simply broadening the staging budget does not remove the tight per-route deadlines in these schedules.

At 2.65 GB/s, the target's entire 2.56 s decode window can carry at most 6.784 GB at that conditional rate. The aligned extent set is 3.94× that amount, requiring at least 74.6% fewer native source bytes even if all those bytes behaved like physical traffic at 2.65 GB/s. This is a cross-capture conditional calculation, not a physical-I/O lower bound. The 10 GB/s previous-cycle run also exceeds the full window's byte budget (26.736 GB / 10 GB/s = 2.674 s) before per-route deadlines are considered.

## Comparison with replacement-only bound

The 86-slot free-warmup Belady replay in `evidence/t5b1-belady-bound.md` reports 13.663 GB of arena-byte miss proxy at 86 slots/pool, a 52.7% reduction against its observed ARC arena-byte proxy. The finite-service replay instead joins actual source read extents (26.736 GB) and reports which bytes miss time deadlines. These values use different byte domains and cannot be subtracted or treated as one oracle comparison. Together they show that replacement-only cache improvement and read scheduling answer separate questions: the former predicts fewer slot-byte proxy misses; the latter still has an over-budget exact source-read set under the observed service-rate scenario. At 86 slots, neither establishes sufficient physical-I/O reduction for 50 tok/s.

The result explains why the historical GPU-only estimate did not translate into chat throughput: the model needs a large reduction in source demand and/or much faster service with earlier, correct releases. It does not establish that 50 tok/s is impossible. In particular, this trace does not show how many `read_start.bytes` reached the SSD, and the idealized schedule holds the observed miss set fixed instead of simulating new prefetch-induced evictions.

## Verification

Focused suite: `ruby spec/splash-iq3-expert-prefetch-50tps/test/iq3_service_deadline_replay_test.rb` — 10 runs, 24 assertions, pass. It covers early/late completion, aggregate bandwidth and reader limits, shared extent deduplication, in-flight staging reservation, holding staging until demand, invalid budgets, staging deadlock, exact extent matching and cycle release. Ruby syntax check passes.

Fail-first sabotage probes were each restored after detection:

- Shifted expert matching by one: exact-extent adapter test failed with `no demand-matched read extents`.
- Replaced mapped deadline with zero: adapter test failed (`Expected: 7, Actual: 0`).
- Removed in-flight staging reservation: staging test failed with `staging capacity exceeded`.

Receipts: `t5b3-previous-cycle.json` and `t5b3-decode-start.json`. Reproduction:

```sh
ruby spec/splash-iq3-expert-prefetch-50tps/test/iq3_service_deadline_replay_test.rb
ruby spec/splash-iq3-expert-prefetch-50tps/tools/iq3_service_deadline_replay.rb \
  --trace spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz \
  --release previous_cycle --rates 2650000000,5000000000,10000000000,15000000000,20000000000,30000000000 \
  --staging-mib 128
ruby spec/splash-iq3-expert-prefetch-50tps/tools/iq3_service_deadline_replay.rb \
  --trace spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz \
  --release decode_start --rates 15000000000,30000000000 --staging-mib 128,512,1024
```
